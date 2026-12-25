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

  K3's Poisson turn-on (`k3_detection`) is fitted afterwards at the fitted forward, as a check.
- **Fit:** Fisher scoring, re-linearised between outer passes:
  - the geometry moves through `alignment_theta`;
  - attenuation and speed move through the forward's base ratios;
  - the T1 reflector is exact in the two-exponential model.
- **Held directions:** steps never move
  - parameters without information;
  - the per-sector sum of the module translations;
  - the `t1_null` weakest eigen-directions of the T1 light block (attenuation, reflector, yield = mean e, threshold),
    with every other parameter profiled.

  None of the four T1 parameters is fixed by itself. The report lists the block's eigen-directions, which ones are
  held, and the errors of the constrained combinations.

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
- `fit` also writes the per-channel e and o with their errors; `closure` writes the truth and the pulls.

## Tests

`crv/tests/test_k2_fit.py`:

- the gradient against finite differences;
- the threshold likelihood against the censored NLL at tau = 0;
- the expected information against the score covariance of pseudo-data;
- closure on linearised rows in float32 and float64, and their agreement;
- the gauges and the degenerate T1 combination;
- `@pytest.mark.slow`: the K7 closure through the forward on the synthetic layer.

## Not yet in

The per-line track-offset marginal (D2, option i): one 2D offset grid per line, shared by all its crossings, with
Gaussian weights and exact chord rows. It adds to this module.
