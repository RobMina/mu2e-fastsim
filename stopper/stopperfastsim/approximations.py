"""W11 (cosmic-muon stopper, field off): the approximations of stages S0-S3a and S6 (cosmic muons -> stop points in
the stopper -> decay or capture at rest -> the decay electron out of the stopper; the stop tag); the scheme is
mu2efastsim.approximations. None has a switch yet."""
from mu2efastsim.approximations import Workflow

W11 = Workflow(
    "W11", "cosmic muons stopping in a free-standing stopper: stop points, decay or capture at rest",
    (),
    fixed={
        "stopper_air_above": "between the stage-C plane above the straws and the stopper the muon crosses air only "
                             "(mean loss): tracker or support material a shallow muon meets before the stopper is not "
                             "counted, and a stopper reaching above that plane is refused",
        "stopper_layers": "the stopper is the boxes of its spec, one uniform material per layer: wraps, fasteners, "
                          "spacers and supports not listed in the spec are air",
        "stopper_range_out": "muon range-out in the stopper: hepsimkernels.transport.step_transport (straggled slab "
                             "loss, CSDA range with range straggling near the end, Highland kinks per step); the stop "
                             "point is placed at the straggled range past the material's mean entry in the step, and "
                             "one that falls in an air gap moves back along the track to the box it left (at most "
                             "5 mm; the rest are counted as stopped_air and dropped)",
        "muon_at_rest": "hepsimkernels.mustop as Geant4 11.3.2 (G4MuonDecayChannel; G4MuonMinusCapture with "
                        "G4MuonMinusBoundDecay, G4EmCaptureCascade's K level and G4ElementSelector): no cascade "
                        "X-rays or Auger electrons, no neutrinos, no nuclear-capture products; nuclear mass A u in "
                        "the bound-decay rate",
        "stop_time": "the stop time is the generated time plus the flight time to the stage-C plane integrated over "
                     "the world bands, plus the path from the plane to the stop at the muon's speed at the plane (the "
                     "slow last centimetres, under a nanosecond, are not resolved)",
        "electron_deltas_local": "S3a: Moller and Bhabha deltas above the cut are not transported: each one's energy "
                                 "is deposited in the stopper piece (or the air) where it is made",
        "electron_photons_listed": "S3a: bremsstrahlung and annihilation photons are listed (energy, position, "
                                   "direction), not transported: no Compton or pair deposits in the stopper",
        "stop_tag_deposit": "S6: the energy a muon leaves in a counter is its mean restricted loss (delta rays above "
                            "1 MeV leave the counter) over its path at the |p| where it entered, at most its kinetic "
                            "energy there, and all of it in the box where it stops: no Landau fluctuations, no deltas "
                            "from neighbouring boxes",
        "stop_tag_energy_threshold": "S6: a counter is lit when that deposit reaches the rule's threshold in MeV: no "
                                     "light yield, attenuation along the bar, photo-statistics or electronics, and "
                                     "the counter's time is the muon's arrival at it",
    },
)

WORKFLOWS = {"W11": W11}
