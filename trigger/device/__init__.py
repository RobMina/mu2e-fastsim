"""Tracker trigger paths (tpr, apr) evaluated on the device from StrawDigis; opt-in, see trigger/device/README.md.

Importing it imports mu2efastsim first, so the hep-simkernels modules it uses read the MU2EFS_ settings (device float,
MU2EFS_DEVICE_DETERMINISTIC, device loops)."""
import mu2efastsim as _mu2efastsim  # noqa: F401
