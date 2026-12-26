# K3: the CRV detection layer

`crvfastsim.objective.k3_detection` is stage K3 of the calibration-from-data plan. Its generic likelihoods are in
`hepsimlib.likelihood.detection`.

## Pulse-efficiency turn-on

Each expected crossing of a SiPM (a row of `crv_observations.sipm_rows`) has an expected photoelectron count `mu`
from the forward, and the data say whether it was seen. The integer thresholds of the digitizer and the pulse finder
(zero suppression, the ADC peak threshold, the PE threshold of the selection) are replaced by a continuous
effective threshold per sector, in PE:

```
p_seen = (1 - eps) E_{a ~ Normal(a_sector, w)} [P(a, mu)]
```

- `P(a, mu)` is the regularized incomplete gamma function: the Poisson tail, exact at integer `a`.
- `w` is a global threshold jitter in PE.
- `eps` is a global plateau inefficiency.

The parameters are `theta = (a_1 .. a_S, log w, log eps)`.

`fit_turn_on` fits them at a fixed forward. `turn_on_nll` is the same objective for JAX, and the joint K2 fit adds
it to the charge and time terms. At a fixed forward, a threshold is measured in units of that forward's PE: it is
degenerate with an overall light scale. `turn_on_table` gives the binned efficiency per sector next to the model.

Which rows to use:

- Self-tagged rows (`in_seed`) bias an efficiency upward. Use `leave_one_out_rows` for CRV-only lines.
- Ambiguous rows count as seen.
- Seen rows need `mu > 0`: `fit_turn_on` refuses a seen row with no expected light.

Not modelled: accidental pulses. `p_seen` has no term for a dark or background pulse inside the row's time window,
and `sample_seen` draws none, so the closure cannot see this. On data an accidental makes a low-`mu` row look seen,
which pulls the thresholds down and the widths up. Keep the time window narrow, or add `1 - exp(-rate * window)`
before fitting real rows (a model choice, open).

A parameter that ends on a bound is held for the errors: its `sigma` is NaN and the covariance covers the
parameters away from their bounds.

## Background remainder

Off-track and out-of-time pulse counts per channel are Poisson with
`exposure * (known_rate + background_scale * template_rate)`:

- `known_rate` is the physics, from `dark_known_rate`: the SiPM law's dark rate times the Borel tail of one
  avalanche above the effective threshold, plus afterpulses.
- `template_rate` is the empirical background library.
- `fit_background_remainder` fits `background_scale >= 0` per group. It is censored at zero when the physics already
  explains the counts, and it reports the profile interval and the 95% upper limit.

## Closure

`sample_seen` and `sample_background` draw from exactly these models. Use them for the K7 closure on pseudo-data at
known parameters before any number is quoted. Fits to detector data are private: no raw KPP numbers go in public
repos.
