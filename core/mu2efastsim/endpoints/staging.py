"""Streamed Mu2e-internal inputs (copy, compute, delete): hependpoints.staging with the Mu2e settings.

The mechanism is hependpoints' (its docs/staging.md): the job announces its node and tmpfs dir in ``<job dir>/inbox``,
the kit pipes each file from the FNAL host through the kit host into it (``ssh <fnal> cat`` -> ``srun --overlap ...
cat >``), checks its md5, rehashes the directory against the pinned manifest and touches ``ready``; the job's EXIT
trap deletes the inputs and writes ``out/cleanup.txt``, without which ``results`` refuses. Node-shared caches (the
tier-1b library of chain_point, the crv_response inputs) use flock'ed holder files, pruned with squeue. This module
keeps the Mu2e names: FnalSource ($FASTSIMKIT_FNAL_HOST, mu2efastsim.site.crv_data()), the job output variable
($M2FS_OUT), the kit's inbox comment and the refusal wording; the tasks (chainpoint, the kit_uva delegates) keep their
own prefixes, lock names, budgets and file sets.
"""
from __future__ import annotations

from typing import Mapping, Optional, Sequence

from hependpoints import staging as _staging
from hependpoints.staging import (ChannelSlots, NodeLocks, StagingError, StreamedTask, cache_state_shell,  # noqa: F401
                                  node_cache_key, parallel, read_inbox, stage_dir, stream_entries, stream_file,
                                  stream_rate, wait_budget_s, wait_shell)

from mu2efastsim import site

from . import mu2e_config as cfg

OUT = cfg.OUT_VAR
INBOX_NOTE = "      # read by the kit, which then streams the inputs in"


class FnalSource(_staging.SshCatSource):
    """Where the Mu2e-internal inputs live: read with `ssh <host> cat`, never copied to the kit host's disk.
    ``host`` defaults to $FASTSIMKIT_FNAL_HOST and ``root`` to mu2efastsim.site.crv_data()."""
    label = "chain_point"

    def __init__(self, host: str | None = None, root: str | None = None, runner=None):
        super().__init__(host, root or site.crv_data(), runner)

    def default_host(self) -> str:
        return site.fnal_host()


def cleanup_trap(dir_var: str = "L", first: str = "", strict: bool = False) -> str:
    """The EXIT trap deleting $<dir_var> with its line in $M2FS_OUT/cleanup.txt."""
    return _staging.cleanup_trap(dir_var, OUT, first=first, strict=strict)


def node_cache_shell(cache: str, lock: str, hold: str, release: str, label: str, subdirs: Sequence[str] = ()) -> str:
    """hold/release of a node-shared cache under /dev/shm, its deletion recorded in $M2FS_OUT/cleanup.txt."""
    return _staging.node_cache_shell(cache, lock, hold, release, label, subdirs, OUT)


def inbox_shell(words: Sequence[str], comment: str = INBOX_NOTE) -> str:
    return _staging.inbox_shell(words, OUT, comment)


def wait_record_shell(extra: Optional[Mapping[str, str]] = None) -> str:
    return _staging.wait_record_shell(OUT, extra)


def require_receipt(out, name: str) -> None:
    """Refuse a fetched result without the job's deletion receipt (out/cleanup.txt)."""
    _staging.require_receipt(out, name, label="fastsimkit", what="Mu2e-internal inputs")
