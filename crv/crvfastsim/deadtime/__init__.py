"""CRV beam-induced deadtime as the stock analysis defines it (opt-in; nothing else in crvfastsim imports this package).

The stock estimate (Mu2e CRV deadtime study, Run 2 conditions) counts the fraction of selected conversion-electron
events with beam background mixed in that the CRV vetoes. A cosmic-ray sample enters only through the per-sector
PE/cluster thresholds of the last rung.

- ``ladder``: the selection, the veto rule and its rungs; vectorised, float32 or float64.
- ``nts``: EventNtuple skim (uproot) to the flat arrays ``ladder`` reads.
- ``sectors``: coincidence position and sector type to a sector name, from an Offline counters file.

See ``crv/docs/deadtime-mc.md``.
"""
