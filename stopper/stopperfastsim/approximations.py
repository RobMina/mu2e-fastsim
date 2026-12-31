"""W11 (cosmic-muon stopper, field off): the approximations of stages S0-S5 and S6 (cosmic muons -> stop points in
the stopper -> decay or capture at rest -> the decay electron out of the stopper and on through the tracker,
field off, digitised and fit as a line, into the calorimeter; the stop tag); the scheme is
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
                        "X-rays or Auger electrons, no neutrinos, no nuclear-capture products (S6's "
                        "capture_products_library adds their module pulse); nuclear mass A u in the bound-decay rate",
        "stop_time": "the stop time is the generated time plus the flight time to the stage-C plane integrated over "
                     "the world bands, plus the path from the plane to the stop at the muon's speed at the plane (the "
                     "slow last centimetres, under a nanosecond, are not resolved)",
        "electron_deltas_local": "S3a: Moller and Bhabha deltas above the cut are not transported: each one's energy "
                                 "is deposited in the stopper piece (or the air) where it is made",
        "electron_photons_listed": "S3a: bremsstrahlung and annihilation photons are listed (energy, position, "
                                   "direction), not transported: no Compton or pair deposits in the stopper",
        "photons_uncollided_to_calo": "S5: S3a photons of at least 1 MeV go straight to their first disk entry if "
                                      "they leave the stopper's padded box and cross the air uncollided (conversion "
                                      "+ Compton, gammasec option 0; photoelectric and Rayleigh not counted); one "
                                      "that interacts is dropped with its scattered photon and pair, the tracker "
                                      "and its supports are not in the way, and its time is the decay time plus the "
                                      "straight distance to where it was made at c",
        "stop_tag_deposit": "S6: the energy a muon leaves in a counter is its mean restricted loss (delta rays above "
                            "1 MeV leave the counter) over its path at the |p| where it entered, at most its kinetic "
                            "energy there, and all of it in the box where it stops: no Landau fluctuations, no deltas "
                            "from neighbouring boxes",
        "stop_tag_energy_threshold": "S6: a counter is lit when that deposit reaches the rule's threshold in MeV: no "
                                     "light yield, attenuation along the bar, photo-statistics or electronics, and "
                                     "the counter's time is the muon's arrival at it",
        "capture_products_library": "S6 (capture-rescore): a mu- nuclear capture lights the module with the "
                                    "probability Geant4 (stopper/g4/mucap, ShieldingM, the stack alone in air, every "
                                    "capture product transported) gives for captures in the stop's layer, at the "
                                    "capture time plus the offset of a pulsing Geant4 capture drawn in that layer; a "
                                    "counter lights when its deposits (raw by default, Birks-quenched with "
                                    "capture-library --energy edep_q) collected over the rule's window reach the "
                                    "rule's threshold, at that crossing time; no dependence on the stop's place within the layer beyond the "
                                    "gun's population average, and no pulse from products later than g4mucap's "
                                    "tmax_ns (default 25 us of global time after the stop)",
        "stock_readout_steps": "S6 (P3 step C, stock readout): the counter steps handed to the stock CRV response "
                               "are S3a's segments in counter boxes (each carrying the box's deposit shared by the "
                               "segments' continuous losses) and its deltas as zero-length steps at their birth "
                               "points, plus g4mucap's capture-product steps; electron step times from the path at "
                               "the segment's start speed, deltas at their parent segment's time and direction; "
                               "the stopping muon's own steps are not included (no SiPM recovery or afterpulsing "
                               "after its pulse)",
        "electron_air_to_envelope": "S3b: from the stopper to the tracker envelope the decay electron goes straight "
                                    "through air only, with the fluctuated electron loss of trkfastsim "
                                    "fieldsteps.electron_loss and no scattering: frames, supports and other material "
                                    "outside the envelope are not counted",
        "electron_tracker_field_off": "S3b: in the tracker envelope the electron is carried by trkfastsim "
                                      "fieldsteps.transport with no field (straw gas, walls, wires, optional interior "
                                      "shells; electron loss and a Highland kink per 20 mm chord)",
        "electron_secondaries_dropped": "S3b: deltas and photons the electron makes after it leaves the stopper are "
                                        "not transported: their energy leaves the track",
        "electron_flight_time": "S3b: the electron's time at the envelope is the stop time plus the decay time plus "
                                "its path in the stopper and the air at its speed where it leaves the stopper",
        "tracker_window_shift": "S4: each event's clock is moved so the readout window starts where the configured "
                                "trigger time puts it (t - t_ref + offset); the digitiser's off-spill window, noise "
                                "and dead time are those of the conditions given, and steps outside the window are "
                                "counted, not moved",
        "tracker_line_fit": "S4: the electron's track is the stock-matched off-spill line chain (SimpleTimeCluster, "
                            "LineFinder, F2 KinematicLine at a fixed 2 GeV/c, no material): scattering of the 10-50 "
                            "MeV electron is not modelled in the fit, and the fit's time runs downward along "
                            "the line as for a cosmic (S7 takes the time at the stopper back from the hits)",
        "calo_entry_straight_air": "S5: from the tracker envelope to the first calorimeter disk entry (front face or "
                                   "inner edge, the library's own envelope) the electron goes straight through air "
                                   "with the fluctuated electron loss and no scattering: tracker supports, cables and "
                                   "calorimeter front plates outside the envelope are not counted",
        "calo_library_cosmic_entrants": "S5: the decay electron's shower is drawn from the W7 per-entrant library "
                                        "(conversion-electron donors, energies not rescaled): a 10-50 MeV entrant "
                                        "takes the energy of a donor in its cell; calo_entry.coverage measures that "
                                        "mismatch",
        "calo_window_placement": "S5: W7's chain has the on-spill readout window, so each stop's calorimeter "
                                 "entrants are moved together to put the first at 700 ns in it, run as one calo "
                                 "event with no reco bunch-time smear, and the clusters moved back onto the "
                                 "event's clock: entrants more than 600 ns after their stop's first are dropped "
                                 "(counted), and different stops of one event do not share a waveform (no pile-up "
                                 "between them)",
        "stopper_preselect_pad": "S1: only muons whose straight line from the vertex passes within the "
                                 "pre-selection pad (default 3000 mm, --pad) of the stopper's bounding box are "
                                 "carried through the world; a muon scattered in from farther is lost. Measured "
                                 "on the W11 study stoppers against a 4000 mm pad (each stop's pre_pad_mm): 3000 "
                                 "mm loses 0.12 % of the stops (95 % upper limit at most 0.42 % per stopper), "
                                 "where 2000 mm loses 0.8 % and 1000 mm 6.9 %; 3000 mm costs about 1.2x the S0-S2 "
                                 "job time of 1000 mm",
    },
)

WORKFLOWS = {"W11": W11}
