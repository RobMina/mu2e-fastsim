# K2 fit to cosmic data (`crvfastsim.objective.k2_fit`)

This module fits the CRV response and the alignment geometry jointly to cosmic observation rows (K6 verdict). It is
stage K2 of the calibration-from-data plan. The Asimov forecast of the same model is `k2_forecast`. The module
docstring has the full model; this page covers how to use it.

## Inputs

- **Lines:** NPZ with `x0, z0, t0, sx, sz` (detector frame, y = 0), the same lines that made the rows.
- **Rows:** NPZ from `crv_observations rows`. The fit takes the eligible rows of crossed bars. Windows are centred on
  each row's `nominal_time_ns`, as the rows were selected. The conditions CSV that the rows were made with sets the
  time reference: CRVTime 332 for the CRT runs. A second fit on rows made with the 304 conditions gives the 332 − 304
  systematic.
- **Alignment (optional):** JSON with the tmplfit-joint covariance (`cov`, or `covs` averaged) and optionally `theta`.
  It becomes a Gaussian prior on the poses and slope scales.

## Model in brief

- The rows are exact chords through the expected forward; the row model is the censored log-normal model of the
  forecast.
- **Detection (D1, option A):** an effective threshold `tau` per sector, in the normalised detection-outcome form.
  - silent rows contribute −log P(miss; thr0 + tau);
  - seen rows contribute −log f − log P(seen; thr0 + tau) + log P(seen; thr0).

  Its expected information (`detection_information`) is the Bernoulli of the outcome at thr0 + tau times the selected
  density at thr0; at tau = 0 it is `censored_information`.
  - P(seen) in the seen rows' ratio is floored at `PS_MIN` = 1e-9 (or 64 machine epsilons in float32). Without the
    floor a seen row far below the threshold, for example an accidental, adds log P(seen; thr0) ≈ −708 and makes
    the NLL unbounded below.
  - A row with P(seen) below `PS_MIN` at either threshold adds only the Bernoulli of its outcome to the information.
    Dividing by its P(seen) would overflow. K3's Poisson turn-on (`k3_detection`) is fitted
  afterwards at the fitted forward, as a check.
- **Fit:** Fisher scoring, re-linearised between outer passes:
  - the geometry moves through `alignment_theta`;
  - attenuation and speed move through the forward's base ratios;
  - the T1 reflector is exact in the two-exponential model.
- **Held directions:** steps never move
  - parameters without information (diagonal at most 1e-12 of the largest);
  - e[c] and o[c] of a channel with rows but no seen row (its charge offset has only an upper bound);
  - a parameter whose information vanishes during scoring, from that iteration on (listed in `lost_information`);
  - the per-sector sum of the module translations;
  - the `t1_null` weakest eigen-directions of the T1 light block (attenuation, reflector, yield = mean e, threshold),
    with every other parameter profiled.

  None of the four T1 parameters is fixed by itself. A held T1 direction keeps its eigen-coordinate in the block's
  coordinates; the fit then moves along the profiled flat direction W (the other parameters re-optimised), and the
  pulls compare with the truth moved along W onto the held values. The report lists the block's eigen-directions,
  which ones are held, and the errors of the constrained combinations.
- **Rows' geometry:** each row carries the derivatives in its own module's 11 geometry columns (its sector's pose,
  the slope scales, its module's translations).
  - The clipped chord length is carried exactly between re-linearisations (`clip_fraction`, `chord_span`,
    `clipped_end_terms`), as in the marginal below.
  - The forward's row structure (substep counts and table keys per chord chunk) is discrete. The exact-chord fit keeps
    one per chord set (`structure`) and reuses it at later references and finite-difference steps, so a small
    geometry move does not jump a row between structures; a chord that newly enters its bar gives a new one. The
    marginal's job forward does not share it (its geometry is held).
  - The forward counts each substep by the fraction of its interval inside the scintillator or a fibre
    (scint-fibre-fastsim `boundary="fractional"`). The sampled chain's midpoint sum jumps by a substep's light
    (0.002 to 0.05 in log PE) where a fibre hole or face crosses a substep centre, while its derivative is the
    continuous model's; the outer passes then chased the jumps and never converged.

## Commands

```bash
python -m crvfastsim.objective.k2_fit closure LINES.npz COUNTERS out.json --detector-z0-mm Z0 \
    --truth truth.json --alignment align.json --dtype float64
python -m crvfastsim.objective.k2_fit fit LINES.npz ROWS.npz COUNTERS out.json --detector-z0-mm Z0 \
    --alignment align.json --dtype float64
```

- `closure` (K7): samples pseudo-data from the model at known parameters, with the forward at the truth's geometry
  and response. It then fits from the nominal start and writes the pulls. Run it before quoting any number from data.
- Both commands take `--dtype float32` too; run both precisions and compare.
- The outputs contain detector data: keep them private.

## Report (JSON)

- `globals`: the value and sigma of every global; held globals are marked.
- `sectors`: the yield (mean e) and the time zero (mean o) per sector, with errors.
- `t1_block`: the held and constrained T1 directions.
- Convergence: `n_outer`, `shifts` (the largest linearised move in sigma per pass), `converged`.
- `negative_variance`: parameters whose covariance diagonal is negative (their sigma is NaN); empty for a sample that
  constrains them.
- `fit` also writes the per-channel e and o with their errors; `closure` writes the truth and the pulls.

## Tests

`crv/tests/test_k2_fit.py`:

- the gradient against finite differences;
- the threshold likelihood against the censored NLL at tau = 0;
- the expected information against the score covariance of pseudo-data, at tau = 0 and away from it;
- the detection information against 2D quadrature of one row near threshold;
- the row geometry columns and the clip fraction;
- closure on linearised rows in float32 and float64, and their agreement;
- the gauges and the degenerate T1 combination (and pulls invariant along the flat directions);
- a never-seen channel is held, and scoring holds a parameter whose information vanishes;
- unlit rows add a small, finite detection information, and seen rows far below the threshold keep a bounded NLL;
- `@pytest.mark.slow`: the K7 closure through the forward on the synthetic layer.

## Track-position marginal (`k2_marginal`, D2 option i)

With `--position-sigma-mm S > 0`, the fit and the closure integrate each line's likelihood over its offset
(δx, δz) at the CRV. The prior is N(0, S²) per coordinate, and one grid per line is shared by all its crossings.
The rows must come from `crv_observations rows --neighbours n`, so that the neighbour bars are observed too; take
n of about S × n_sigma / bar width.

- **Grid:** the cells of each coordinate have their edges at every bar face read on it, shifted by the chord's
  half-extent: T1 reads δx, EX and T2 read δz. A fully-inside cell takes its centre with its exact Gaussian mass; a
  strip takes Gauss-Legendre points. The 2D product grid is pruned on the 1D posteriors. The grid is re-planned at
  each reference's faces, so the strips follow the faces as the fit moves the geometry.
- **Rows:** at each node of its own across coordinate, a row is the exact chord of the forward, clipped to the bar's
  faces. The other coordinate moves the line along the bar and enters at first order. Layers where that move could
  reach a bar end do not read the line. An offset on which a line reads no layer takes a few Gauss-Hermite nodes.
- **Geometry across the bars:** the clipped chord length is exact in the geometry (the clip fraction at the moved
  chord centre), not linear: near a face log length is singular. The rest of the geometry dependence is linear (the
  unclipped chord's derivatives, smooth at the faces) and re-linearised per outer pass. Bars within 20 mm
  (`Marginal.reach_mm`) of the moved chord get jobs too, so that a bar the geometry moves under the chord is lit at
  the next reference. The clip fraction floors the chord's half-extent at 0.5 mm: for near-vertical chords the
  geometry slope at a face is underestimated (less information, no bias at the reference).
- **Unlit bars:** a bar the moved line misses is silent, or carries a pulse with probability `--p-accidental`; a seen
  row of a lit bar is lit or accidental.
- **Geometry held (user decision 2026-12-28, option C):** the marginal fit holds every geometry parameter at its
  start (the data fit at `theta0`, the alignment's: the CLI requires `--alignment`; the closure at the truth) and
  fits the response only. The report lists them in `held_fixed` and records `marginal.hold_geometry` and
  `marginal.geometry_held_at`. Floated, the geometry stalled at 0.3-1 σ per outer
  pass whatever the fixture size: chords nearly along a bar's thickness (half-extent 0.01-0.2 mm) at a side face
  have a clip fraction that is nearly a step, floored to a 1 mm ramp and sampled by ~2 mm nodes, so the linearised
  geometry gradient was off by factors of 2-10 (the response gradients agree to ~1%). The geometry comes from the
  exact-chord fit and the alignment; its uncertainty is not in the marginal's response errors. Floating it needs the
  exact face derivative (the boundary term of the offset integral: option D, a possible follow-up, not started);
  `hold_geometry=False` (Python only) keeps the old behaviour for that work.
- **Fit:** Fisher scoring uses the posterior-averaged row information. The covariance is the Louis information (the
  averaged information minus the per-line posterior covariance of the node scores).
- **Closure:** offsets are drawn continuously from the prior, and the pseudo-data come from the exact clipped chords
  of the moved lines at the true geometry, so the closure tests the quadrature too.
- **Memory:** the node rows keep float32 derivatives in the row geometry columns. The 2D grid and its pairs are built
  per block of whole lines and evaluated in chunks.

The cost per outer pass is one forward chord per (line, node, bar in reach). It is reported in the log as
`marginal plan: N nodes, M chord jobs`.

Tests: `crv/tests/test_k2_marginal.py`:
- chord clipping; the grid weights and jobs;
- the gradient against finite differences;
- the σ → 0 limit equals the exact-chord likelihood;
- the plan follows the reference's faces;
- the real forward's exact-length rows predict a sector translation at the faces;
- closure with a fake job forward in float32 and float64 (one test each), the geometry held; the float32 likelihood,
  gradient and Louis information against float64;
- geometry moves of several strip widths keep the NLL finite with a matching gradient;
- blocks and chunks do not change the likelihood; rows outside the layout are dropped and the rest keep their mapping;
- skipped until option D: closure with sector translations of 5-6 mm under a broad prior (the geometry floated);
- slow: the mean Louis information against the score covariance of pseudo-data;
- an offset on which a line reads no layer gets Gauss-Hermite smooth nodes and no jobs; the gradient on such lines;
- opt-in (`K2_FORWARD_CLOSURE=1`, too heavy for CI): the closure through the real forward. Apart from the
  exact-length geometry test, the marginal's real-forward route has no automated coverage in CI.
