"""W9 (CRV module design figures of merit): the approximations of python -m crvfastsim.design evaluate.

None has a switch yet; each is listed with what stock does instead (mu2efastsim.approximations scheme).
"""
from mu2efastsim.approximations import Workflow

WORKFLOW = Workflow(
    "W9", "CRV module design figures of merit",
    (),
    fixed={
        "primary_muon_lines": "Geant4 transport of CRY muons with secondaries (here: primary muons only, carried to "
                              "the CRV plane through the world by the fast stage-C transport when the sample has "
                              "CRV-entry states, then straight lines with the stock range-out loss in the designed "
                              "stack (bars, absorbers, module sheets; straggled stop point), by default with no "
                              "material between the MSC plane and the bars (FomConfig.below / --below-gdml: the "
                              "stock below-plane material on the lines, or as scattered replicas); no scattering "
                              "inside the CRV, no secondaries)",
        "scaled_optics": "photon lookup tables made by the stock optical simulation for each counter cross-section, "
                         "fiber and length (here: the nearest stock table, scaled; fiber via the stock yield ratio)",
        "expected_pe_poisson": "stock photons, SiPM, waveforms and pulse reco on Geant4 steps (here: expected PE per "
                               "counter end, Poisson, no visible-energy fluctuations, calibrated at nominal)",
        "coincidence_rule": "stock CrvCoincidenceFinder with time, slope and distance cuts (here: k-of-N layers, "
                            "same-plus-adjacent PE threshold, the slope window and spread over every k-layer "
                            "combination of the crossed counters lit to half the PE threshold, per read-out side "
                            "(FomConfig.rect_finder 'any', the default; 'most_lit': the most-lit counter per layer), "
                            "and the minimum cluster PE; no time or distance cuts)",
        "ce_like_proxy": "CE-like track selection on full Geant4 + reco cosmics (here: lines through a cylinder "
                         "about the DS axis)",
        "deadtime_rate_model": "stock CRV response and reco on beam-background frames in the design geometry "
                               "(here: accidental and correlated rates calibrated at the nominal design)",
        "swap_scaled_prisms": "the lookup table of each prism section from the stock optical simulation (here, in a "
                              "module swap with prism optics 'scaled': a reference prism table read at the affinely "
                              "mapped point, the light carried by the true path and the perimeter ratio; optics "
                              "'native' reads the section's own table)",
        "swap_coincidence_groups": "a coincidence finder for the swapped modules (here: rectangular modules with the"
                                   " stock layer count join their sector type, as the stock finder does; others, by "
                                   "default, the better of a search alone with their own k of N and a search with "
                                   "their sector type over the parent's layer slots, an upper bound on P_miss when "
                                   "both run; swap --mixed alone or slots for either search only)",
    },
)
