"""Validation of emitted independent native-CRY shard exposures.

The generic checks (device sampling provenance, seed uniqueness, exact live-time sum) are cryjax.receipts; this module
adds the Mu2e receipt fields (cosmic configuration, CosmicTimeOffset, over-energy carry, art event ranges) and keeps
its error messages.
"""
from cryjax.receipts import Exposure, is_positive_finite as _positive_finite, sampling_settings, valid_device_receipt
from cryjax.receipts import valid_sampling


GENERATOR = "native-cry-1.7"
DEVICE_GENERATOR = "jax-cry-1.7"
COSMICMU_GENERATOR = "jax-cosmicmu-ecomug"      # single muons, mu2efastsim.cosmic_mu (no CRY shower fields)
EXTRACTED_V04_GDML_SHA256 = "5b357107ac740de5df770066b6428c1a58ec61e0349380219ab08dd9d1ace3d9"
RUN2_V10_GDML_SHA256 = "0b2e2d21428e1adaf5d0053285678b16098982ddd55aae5029a19798e9b335eb"   # mu2e_run2_v10.gdml


def _integer(value, lower, upper):
    return type(value) is int and lower <= value <= upper


def merge_receipts(records):
    """Refuse mixed/duplicate native shards; legacy all-table records retain their contract."""
    native = ["native_generator" in r for r in records]
    if not any(native):
        return {}
    if not all(native):
        raise ValueError("native generator merge: cannot mix native and table shards")
    # the device sampling Mu2e uses: the sea-level table, 300 m subbox, latitude 41.8, 2021-06-21 (cry_tables.load)
    sea_level = sampling_settings(altitude_m=0, latitude=41.8, date="2021-06-21")
    receipts, exposure, ranges, signature = [], Exposure(), {}, None
    for record in records:
        receipt = record["native_generator"]
        if not isinstance(receipt, dict) or receipt.get("generator") not in (GENERATOR, DEVICE_GENERATOR,
                                                                              COSMICMU_GENERATOR):
            raise ValueError("native generator merge: invalid generator receipt")
        if receipt["generator"] == DEVICE_GENERATOR and not (
                valid_sampling(receipt.get("sampling"), sea_level)
                and valid_device_receipt(receipt, capacities=("particle_capacity", "selected_capacity"),
                                         devices=("cuda:", "gpu:"))):
            raise ValueError("native generator merge: invalid device sampling provenance")
        count, seed, live = (receipt.get(k) for k in ("accepted_events", "seed", "live_seconds"))
        if (not _integer(count, 1, 2**20 - 1) or not _integer(seed, 0, 2**64 - 1)
                or not _positive_finite(live)
                or not _integer(record.get("generated_events"), count, count) or record.get("live_seconds") != live):
            raise ValueError("native generator merge: invalid count, seed or live exposure")
        if receipt["generator"] == COSMICMU_GENERATOR:
            current = {k: receipt.get(k) for k in ("generator", "cosmic_config", "cosmic_time_offset", "flux",
                                                  "generation_surface", "rng", "dtype")}   # batch: muons do not depend on it
            complete = (isinstance(current["flux"], str) and isinstance(current["generation_surface"], dict)
                        and _integer(receipt.get("batch"), 1, 2**26))
        else:
            current = {k: receipt.get(k) for k in ("generator", "cosmic_config", "cosmic_time_offset",
                                                  "stock_overenergy_accumulation", "raw_batch_size", "sampling", "rng",
                                                  "particle_capacity", "selected_capacity")}
            complete = (current["stock_overenergy_accumulation"] is True
                        and _integer(current["raw_batch_size"], 1, 100000))
        if (not isinstance(current["cosmic_config"], dict) or not current["cosmic_config"]
                or not isinstance(current["cosmic_time_offset"], str) or not complete):
            raise ValueError("native generator merge: incomplete configuration provenance")
        if signature is not None and current != signature:
            raise ValueError("native generator merge: incompatible generator configurations")
        signature = current
        event_range = receipt.get("event_range")
        if not isinstance(event_range, dict):
            raise ValueError("native generator merge: missing event range")
        run, subrun, first, last = (event_range.get(k) for k in ("run", "subrun", "first_event", "last_event"))
        if (not _integer(run, 0, 2**31 - 1) or not _integer(subrun, 0, 2**28 - 1)
                or not _integer(first, 1, 2**20 - 1) or not _integer(last, first, 2**20 - 1)
                or last - first + 1 != count):
            raise ValueError("native generator merge: invalid packed event range")
        if seed in exposure.seeds:
            raise ValueError("native generator merge: repeated fresh-source seed")
        for a, b in ranges.get(subrun, []):
            if first <= b and a <= last:
                raise ValueError("native generator merge: overlapping event identifiers")
        ranges.setdefault(subrun, []).append((first, last))
        exposure.add(seed, live)
        receipts.append(receipt)
    return {"generator": signature["generator"], "live_seconds": exposure.live_seconds,
            "native_generators": receipts}
