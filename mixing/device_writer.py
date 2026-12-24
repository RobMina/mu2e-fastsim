"""Writer processes of the pipelined device loop (`device_pipeline_processes` P > 0).

The host checks and file writes of a batch (Backend._finish: the ROOT or occupancy files and the sampling receipt)
run in one of P spawned processes instead of the collecting thread, so they do not share the interpreter lock with
the dispatching thread and with each other. The collecting thread downloads the batch, drops the padded rows of
every masked output table (`compact`: the same rows, in the same order, under an all-true mask; a slice when the
valid rows come first), copies the large arrays into one shared-memory block (`share`: only a descriptor crosses the
process queue), and waits for its process; the block is unlinked when the process is done. The files are those of
the in-thread writer.

This module imports no JAX at load: a writer process sets JAX_PLATFORMS=cpu before it imports the backend module,
so it never opens the device.
"""
import os
from types import SimpleNamespace

import numpy as np

_finisher = None


def state(backend):
    """The picklable part of a Backend that Backend._finish reads."""
    return {"capacities": backend._capacities, "batch_events": int(backend.layout.batch_events),
            "metadata": {name: backend.metadata[name] for name in ("rng", "model_kind", "sampling_receipt")},
            "premix": getattr(backend, "_premix", None) is not None, "output_mode": backend.output_mode,
            "output_compression": backend.output_compression,
            "sector_names": getattr(backend, "_sector_names", None)}


def init(values):
    """Process initializer: a stand-in carrying exactly the attributes Backend._finish reads."""
    global _finisher
    os.environ["JAX_PLATFORMS"] = "cpu"
    from .device_backend import Backend
    finisher = SimpleNamespace(_capacities=values["capacities"],
                               layout=SimpleNamespace(batch_events=values["batch_events"]),
                               metadata=values["metadata"], _premix=True if values["premix"] else None,
                               output_mode=values["output_mode"], output_compression=values["output_compression"],
                               _sector_names=values["sector_names"])
    finisher.finish = lambda request, host, path: Backend._finish(finisher, request, host, path)
    _finisher = finisher


def finish(request, host, path):
    return _finisher.finish(request, host, path)


SHARED_MIN_BYTES = 1 << 16     # arrays at least this large cross in shared memory, the rest in the task message
_ALIGN = 64


def share(host):
    """Parent side: the batch with its large arrays copied into one new shared-memory block, replaced by
    (offset, shape, dtype) descriptors. Returns the block (the caller unlinks it once the writer is done) and the
    skeleton to send."""
    from multiprocessing import shared_memory
    leaves = []

    def walk(value):
        if isinstance(value, dict):
            return {key: walk(item) for key, item in value.items()}
        if isinstance(value, np.ndarray) and value.dtype.kind in "biufc" and value.nbytes >= SHARED_MIN_BYTES:
            leaves.append(value)
            return _Shared(len(leaves) - 1, value.shape, value.dtype.str)
        return value
    skeleton = walk(host)
    offsets, total = [], 0
    for value in leaves:
        offsets.append(total)
        total += -(-value.nbytes // _ALIGN) * _ALIGN
    block = shared_memory.SharedMemory(create=True, size=max(total, 1))
    try:
        for value, offset in zip(leaves, offsets):
            np.ndarray(value.shape, value.dtype, buffer=block.buf, offset=offset)[...] = value
    except BaseException:
        block.close()
        block.unlink()
        raise
    return block, {"offsets": offsets, "skeleton": skeleton}


class _Shared:
    """Descriptor of one array in the shared block: leaf index, shape, dtype string."""
    __slots__ = ("index", "shape", "dtype")

    def __init__(self, index, shape, dtype):
        self.index, self.shape, self.dtype = index, tuple(shape), dtype


def finish_shared(request, name, shared, path):
    """Writer side of `share`: map the block, rebuild the batch as views into it, finish, release the views."""
    from multiprocessing import shared_memory
    block = shared_memory.SharedMemory(name=name, track=False)
    offsets = shared["offsets"]

    def walk(value):
        if isinstance(value, dict):
            return {key: walk(item) for key, item in value.items()}
        if isinstance(value, _Shared):
            return np.ndarray(value.shape, np.dtype(value.dtype), buffer=block.buf, offset=offsets[value.index])
        return value
    host = walk(shared["skeleton"])
    try:
        return _finisher.finish(request, host, path)
    finally:
        del host
        import gc
        gc.collect()
        try:
            block.close()
        except BufferError:     # a view still referenced: the mapping stays until the process exits
            import warnings
            warnings.warn(f"writer process kept a reference into shared block {name}; its mapping is released only "
                          "when the process exits", RuntimeWarning)


def compact(host):
    """The downloaded batch with each masked output table reduced to its valid rows (all-true mask): what crosses to
    the writer process. Backend._finish selects the same rows in the same order."""
    output = {}
    for name, table in host["output"].items():
        if isinstance(table, dict) and "mask" in table:
            mask = np.asarray(table["mask"])
            if mask.ndim == 1 and mask.dtype.kind == "b":
                n = int(np.count_nonzero(mask))
                if mask[:n].all():      # valid rows first (the usual output order): a slice, no copy
                    table = {key: np.asarray(value)[:n] for key, value in table.items() if key != "mask"}
                else:
                    table = {key: np.asarray(value)[mask] for key, value in table.items() if key != "mask"}
                table["mask"] = np.ones(n, bool)
        output[name] = table
    return {**host, "output": output}


def pool(backend, processes):
    """P spawned writer processes for this backend (spawn: the parent holds a device runtime and threads)."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    return ProcessPoolExecutor(processes, mp_context=multiprocessing.get_context("spawn"), initializer=init,
                               initargs=(state(backend),))
