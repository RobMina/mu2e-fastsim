"""W11 (cosmic-muon stopper, field off): the approximations of stages S0-S2 (cosmic muons -> stop points in the
stopper -> decay or capture at rest); the scheme is mu2efastsim.approximations. None has a switch yet."""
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
        "stop_time": "the stop time is the generated time plus the path to the stop at the speed of the muon at the "
                     "stage-C plane (the slow last centimetres, under a nanosecond, are not resolved)",
    },
)

WORKFLOWS = {"W11": W11}
