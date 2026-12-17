"""source-compare: the fast CRV chain's response to two cosmic sources on the same target box, kinetic-energy cut and
world, per live second: device CRY showers (mu2efastsim.cry_device) and single muons (mu2efastsim.cosmic_mu, the
EcoMug method).

    runchain native --jax --gen device|cosmicmu --gen-events N --gen-seed S --gen-subrun K ... \\
             --save-gen DIR/<shard>.gen.npz --save-reco DIR/<shard>.reco.npz          (one per shard; distinct seeds)
    source-compare cry=DIR_A mu=DIR_B --gdml extracted.gdml --pair mu cry --pair mu cry:mu1 \\
             --plot f64=cry,cry:mu1,mu --outdir OUT

An arm NAME=DIR holds the shards of one source and device float. A shard is the pair <shard>.gen.npz (the generated
rows and the source receipt) and <shard>.reco.npz (pulses and coincidence clusters of the same events, with the bar ->
sector maps); the live time of an arm is the sum of its shards' receipts. Shards of an arm must have distinct seeds.

Event classes, from the rows the source kept (every row crosses the target box): mu1 = one row and it is a muon (the
like-for-like single-muon part of CRY); mu1x = one muon and other species; muN = two or more muons; mu0 = no muon. A
cosmicmu arm is mu1 throughout. NAME:CLASS selects a class of an arm; NAME alone is every event.

Quantities (counts and spectra, compared per live second):
- events and muons through the target box; muon cos(zenith), azimuth and momentum at generation;
- muons whose straight line meets a CRV sector's mother volume (CRSmother_CRV_<sector> in the GDML): geometric, so no
  range-out in the overburden and no scattering; with their cos(zenith), azimuth and momentum;
- per sector type: events with pulses and with coincidence clusters, pulses and clusters, and their multiplicity per
  event; the muon of one-muon events (mu1 and mu1x) with a cluster in that sector type, its cos(zenith), azimuth and
  momentum;
- track-like: muons whose straight line meets TrackerMother (cosmic_prefilter.required_margin <= --trk-margin), all
  and in events with a coincidence cluster (CRV-tagged).
Comparisons (--pair A B: A against the reference B): rate ratios with Poisson errors on both arms; spectra per live
second with a Pearson chi2 over the bins with >= 10 entries in both, and the same for the shapes alone (each spectrum
normalised to its own total). The non-muon CRY species make CRV hits only through the tier-1b library showers when the
asset set turns them on; the transport carries the muons.
"""
import glob
import json
import math
import os
import re

import numpy as np

from mu2efastsim import plots

CLASSES = ("mu1", "mu1x", "muN", "mu0")
MU1, MU1X, MUN, MU0 = range(4)
SECTOR_SELECTION = {"crv": (r"CRSmother_CRV_\w+",), "trk": (r"TrackerMother",)}
BINS = {"cosz": np.linspace(0.0, 1.0, 41), "phi": np.linspace(-math.pi, math.pi, 37),
        "logp": np.linspace(-1.0, 3.0, 41)}                      # log10(p / GeV/c)
LABELS = {"cosz": "cos(zenith)", "phi": "azimuth atan2(d_z, d_x) [rad]", "logp": "log10(p / GeV/c)"}
CLUSTER_EDGES = np.array([1, 2, 3, 4, 5, np.inf])
PULSE_EDGES = np.array([1, 2, 3, 4, 5, 9, 17, 33, 65, np.inf])
SHARD_SHIFT = 48              # global event key = shard << 48 | (subrun << 20 | event)


# ----------------------------------------------------------------------------------------------- loading
def shards(path):
    """(gen, reco) file pairs of an arm directory, sorted by name."""
    gens = sorted(glob.glob(os.path.join(path, "*.gen.npz")))
    if not gens:
        raise ValueError(f"{path}: no *.gen.npz shards")
    out = []
    for g in gens:
        r = g[:-len(".gen.npz")] + ".reco.npz"
        if not os.path.exists(r):
            raise ValueError(f"{g}: no matching {os.path.basename(r)}")
        out.append((g, r))
    return out


def _cat(parts, dtype):
    return np.concatenate(parts) if parts else np.zeros(0, dtype)


def load_arm(path):
    """Concatenated rows, clusters and pulses of an arm's shards with global event keys, plus its live time."""
    gen = {k: [] for k in ("ev", "pdg", "x", "y", "z", "px", "py", "pz")}
    cl_ev, cl_type, p_ev, p_type = [], [], [], []
    live, accepted, receipts, type_names = 0.0, 0, [], {}
    for i, (g, r) in enumerate(shards(path)):
        G, R = np.load(g, allow_pickle=False), np.load(r, allow_pickle=False)
        receipt = json.loads(str(G["receipt"]))
        if not math.isclose(float(G["live_seconds"]), float(R["live_seconds"]), rel_tol=1e-12):
            raise ValueError(f"{g}: live time differs from its reco file")
        if int(R["n_events"]) != int(G["accepted_events"]):
            raise ValueError(f"{r}: {int(R['n_events'])} events, its gen file {int(G['accepted_events'])}")
        shift = np.int64(i) << SHARD_SHIFT
        for k in gen:
            gen[k].append(G[k] + shift if k == "ev" else G[k])
        cl_ev.append(R["cl_event"].astype(np.int64) + shift)
        cl_type.append(R["cl_type"].astype(np.int64))
        p_ev.append(R["p_ev"].astype(np.int64) + shift)
        p_type.append(R["bar_sectortype"][R["p_bar"].astype(np.int64)])
        type_names.update({int(k): v for k, v in json.loads(str(R["type_names"])).items()})
        live += float(G["live_seconds"])
        accepted += int(G["accepted_events"])
        receipts.append({"shard": os.path.basename(g), "generator": receipt.get("generator"),
                         "seed": receipt.get("seed"), "live_seconds": float(G["live_seconds"]),
                         "accepted_events": int(G["accepted_events"]), "dtype": receipt.get("dtype"),
                         "device": receipt.get("device")})
    seeds = [x["seed"] for x in receipts]
    if len(set(map(str, seeds))) != len(seeds):
        raise ValueError(f"{path}: shards repeat a seed {seeds}")
    generators = sorted({str(x["generator"]) for x in receipts})
    if len(generators) != 1:
        raise ValueError(f"{path}: shards of different generators {generators}")
    gen = {k: _cat(v, np.int64 if k in ("ev", "pdg") else np.float64) for k, v in gen.items()}
    return dict(path=path, live=live, accepted=accepted, generator=generators[0], shards=receipts,
                type_names=type_names, gen=gen, cl_ev=_cat(cl_ev, np.int64), cl_type=_cat(cl_type, np.int64),
                p_ev=_cat(p_ev, np.int64), p_type=_cat(p_type, np.int64))


# ----------------------------------------------------------------------------------------------- per event / muon
def envelopes(gdml):
    from mu2efastsim.cosmic_prefilter import envelopes_from_gdml
    env = envelopes_from_gdml(gdml, SECTOR_SELECTION)
    crv = sorted((e for e in env if e.term == "crv"), key=lambda e: e.name)
    trk = [e for e in env if e.term == "trk"]
    if len(trk) != 1:
        raise ValueError(f"{gdml}: expected one TrackerMother, found {len(trk)}")
    return crv, trk[0]


def build(arm, crv_env, trk_env, trk_margin=0.0):
    """Event table (class, per-type pulse and cluster counts) and muon table (kinematics, event index, geometric
    sector and tracker crossings) of a loaded arm."""
    from mu2efastsim.cosmic_prefilter import required_margin
    g = arm["gen"]
    uev, inv = np.unique(g["ev"], return_inverse=True)
    if len(uev) != arm["accepted"]:
        raise ValueError(f"{arm['path']}: {len(uev)} events with rows, receipts say {arm['accepted']}")
    is_mu = np.abs(g["pdg"]) == 13
    n_rows = np.bincount(inv, minlength=len(uev))
    n_mu = np.bincount(inv, weights=is_mu, minlength=len(uev)).astype(np.int64)
    cls = np.where(n_mu == 0, MU0, np.where(n_mu >= 2, MUN, np.where(n_rows == 1, MU1, MU1X)))
    types = sorted(arm["type_names"])
    tindex = {t: j for j, t in enumerate(types)}

    def per_event(ev, typ, what):
        j = np.searchsorted(uev, ev)
        bad = (j >= len(uev)) | (uev[np.minimum(j, len(uev) - 1)] != ev)
        if bad.any():
            raise ValueError(f"{arm['path']}: {int(bad.sum())} {what} in events without generated rows")
        unknown = ~np.isin(typ, types)
        if unknown.any():
            raise ValueError(f"{arm['path']}: {what} of unknown sector types {np.unique(typ[unknown]).tolist()}")
        col = np.searchsorted(types, typ)
        return np.bincount(j * len(types) + col, minlength=len(uev) * len(types)).reshape(len(uev), len(types))

    events = dict(key=uev, cls=cls, n_mu=n_mu, n_rows=n_rows, types=types, tindex=tindex,
                  clusters=per_event(arm["cl_ev"], arm["cl_type"], "clusters"),
                  pulses=per_event(arm["p_ev"], arm["p_type"], "pulses"))
    o = np.stack([g["x"], g["y"], g["z"]], 1)[is_mu]
    pv = np.stack([g["px"], g["py"], g["pz"]], 1)[is_mu]
    p = np.linalg.norm(pv, axis=1)
    if not (p > 0).all():
        raise ValueError(f"{arm['path']}: muons with zero momentum")
    d = pv / p[:, None]
    muons = dict(event=inv[is_mu], cosz=-d[:, 1], phi=np.arctan2(d[:, 2], d[:, 0]), logp=np.log10(p / 1000.0),
                 sector={e.name: required_margin(o, d, e) <= 0.0 for e in crv_env},
                 trk=required_margin(o, d, trk_env) <= trk_margin)
    return events, muons


# ----------------------------------------------------------------------------------------------- summaries
def _hist(values, edges):
    e = np.r_[-np.inf, edges, np.inf]
    return np.histogram(values, e)[0]


def _kin(prefix, muons, m, out):
    for k, edges in BINS.items():
        out[f"{prefix}_{k}"] = _hist(muons[k][m], edges)


def summarize(events, muons, live, cls=None, names=None):
    """Counts and spectra of one (sub-)arm: every event (cls None) or one class."""
    ev_sel = np.ones(len(events["cls"]), bool) if cls is None else events["cls"] == CLASSES.index(cls)
    mu_sel = ev_sel[muons["event"]]
    names = names or {}
    types = events["types"]
    C, P = events["clusters"], events["pulses"]
    any_cl = (C.sum(1) > 0)
    counts, spectra = {"events": int(ev_sel.sum()), "muons": int(mu_sel.sum())}, {}
    _kin("muon", muons, mu_sel, spectra)
    for s, crossing in muons["sector"].items():
        m = mu_sel & crossing
        counts[f"muons_crossing_{s}"] = int(m.sum())
        _kin(f"crossing_{s}", muons, m, spectra)
    one_mu = (events["n_mu"] == 1)[muons["event"]]
    for j, t in enumerate(types):
        name = names.get(t, str(t))
        cj, pj = C[ev_sel, j], P[ev_sel, j]
        counts[f"events_with_clusters_{name}"] = int((cj > 0).sum())
        counts[f"clusters_{name}"] = int(cj.sum())
        counts[f"events_with_pulses_{name}"] = int((pj > 0).sum())
        counts[f"pulses_{name}"] = int(pj.sum())
        spectra[f"mult_clusters_{name}"] = np.histogram(cj[cj > 0], CLUSTER_EDGES)[0]
        spectra[f"mult_pulses_{name}"] = np.histogram(pj[pj > 0], PULSE_EDGES)[0]
        m = mu_sel & one_mu & (C[muons["event"], j] > 0)
        counts[f"one_muon_events_tagged_{name}"] = int(m.sum())
        _kin(f"tagged_{name}", muons, m, spectra)
    counts["events_with_any_cluster"] = int((ev_sel & any_cl).sum())
    trk = mu_sel & muons["trk"]
    trk_tag = trk & any_cl[muons["event"]]
    counts["tracklike_muons"], counts["tracklike_tagged_muons"] = int(trk.sum()), int(trk_tag.sum())
    _kin("tracklike", muons, trk, spectra)
    _kin("tracklike_tagged", muons, trk_tag, spectra)
    return {"live_seconds": live, "counts": counts, "spectra": spectra,
            "rates_hz": {k: v / live for k, v in counts.items()}}


def _ratio(a, live_a, b, live_b):
    if a == 0 or b == 0:
        return None, None
    r = (a / live_a) / (b / live_b)
    return r, r * math.sqrt(1 / a + 1 / b)


def _chi2(h, live, hr, live_r, shape=False):
    from scipy.stats import chi2 as chi2_dist
    h, hr = np.asarray(h, float), np.asarray(hr, float)
    if shape:
        n, nr = h.sum(), hr.sum()
        if n == 0 or nr == 0:
            return None
        a, b, var = h / n, hr / nr, h / n ** 2 + hr / nr ** 2
    else:
        a, b, var = h / live, hr / live_r, h / live ** 2 + hr / live_r ** 2
    use = (h >= 10) & (hr >= 10)
    ndf = int(use.sum())
    if not ndf:
        return None
    chi2 = float(np.sum((a - b)[use] ** 2 / var[use]))
    return {"chi2": chi2, "ndf": ndf, "p": float(chi2_dist.sf(chi2, ndf))}


def compare(a, b):
    """A (summary) against the reference B: rate ratios and spectrum chi2 (per live second and shape only)."""
    out = {"rates": {}, "spectra": {}}
    for k in sorted(set(a["counts"]) & set(b["counts"])):
        r, e = _ratio(a["counts"][k], a["live_seconds"], b["counts"][k], b["live_seconds"])
        out["rates"][k] = {"ratio": r, "err": e, "a": a["counts"][k], "b": b["counts"][k]}
    for k in sorted(set(a["spectra"]) & set(b["spectra"])):
        out["spectra"][k] = {"rate": _chi2(a["spectra"][k], a["live_seconds"], b["spectra"][k], b["live_seconds"]),
                             "shape": _chi2(a["spectra"][k], a["live_seconds"], b["spectra"][k], b["live_seconds"],
                                            shape=True)}
    return out


def class_fractions(events, muons, live):
    """Per class: events and muons per live second and their fractions."""
    n_ev, n_mu = len(events["cls"]), len(muons["event"])
    out = {}
    for c, name in enumerate(CLASSES):
        e = int((events["cls"] == c).sum())
        m = int((events["cls"][muons["event"]] == c).sum())
        out[name] = {"events": e, "muons": m, "events_hz": e / live, "muons_hz": m / live,
                     "event_fraction": e / max(n_ev, 1), "muon_fraction": m / max(n_mu, 1)}
    return out


# ----------------------------------------------------------------------------------------------- plots
COLORS = ("navy", "crimson", "darkorange", "seagreen", "purple")


def _edges(key):
    for k, edges in BINS.items():
        if key.endswith("_" + k):
            return edges, LABELS[k], True
    if key.startswith("mult_clusters"):
        return CLUSTER_EDGES, "clusters per event", False
    return PULSE_EDGES, "pulses per event", False


def _draw(ax, ax_r, key, sums, labels):
    edges, xlabel, flows = _edges(key)
    ref = None
    for i, (s, lab) in enumerate(zip(sums, labels)):
        h = np.asarray(s["spectra"][key], float)
        h = h[1:-1] if flows else h                                  # drop under/overflow in the drawing
        e = np.array(edges, float)
        x = np.arange(len(h) + 1) if not flows else e
        y = h / s["live_seconds"]
        ax.stairs(y, x, color=COLORS[i % len(COLORS)], label=lab)
        if ref is None:
            ref = h, s["live_seconds"]
            continue
        hr, lr = ref
        ok = (hr > 0) & (h > 0)
        c = 0.5 * (x[:-1] + x[1:])
        r = np.where(ok, (h / s["live_seconds"]) / np.where(ok, hr / lr, 1), np.nan)
        err = r * np.sqrt(1 / np.maximum(h, 1) + 1 / np.maximum(hr, 1))
        ax_r.errorbar(c, r, yerr=err, fmt=".", color=COLORS[i % len(COLORS)], ms=3)
    if any(np.asarray(x["spectra"][key]).sum() > 0 for x in sums):
        ax.set_yscale("log")
    ax.set_ylabel("per live second per bin")
    ax.set_title(key, fontsize=8)
    ax_r.axhline(1, color="k", lw=0.8)
    ax_r.set_ylim(0.5, 1.5)
    ax_r.set_ylabel(f"/ {labels[0]}", fontsize=7)
    if not flows:
        names = [f"{int(a)}" if b == a + 1 else (f"{int(a)}+" if np.isinf(b) else f"{int(a)}-{int(b) - 1}")
                 for a, b in zip(edges[:-1], edges[1:])]
        ax_r.set_xticks(np.arange(len(names)) + 0.5, names, fontsize=7)
    ax_r.set_xlabel(xlabel, fontsize=8)


def plot_grid(outdir, name, rows, sums, labels):
    """One figure: a row per entry of rows (a list of spectrum-key lists), each panel with a ratio strip."""
    import matplotlib.pyplot as plt
    ncol = max(len(r) for r in rows)
    fig = plt.figure(figsize=(4.2 * ncol, 3.6 * len(rows)))
    gs = fig.add_gridspec(2 * len(rows), ncol, height_ratios=[3, 1] * len(rows), hspace=0.55, wspace=0.3)
    for i, row in enumerate(rows):
        for j, key in enumerate(row):
            ax, ax_r = fig.add_subplot(gs[2 * i, j]), fig.add_subplot(gs[2 * i + 1, j])
            _draw(ax, ax_r, key, sums, labels)
            if i == 0 and j == 0:
                ax.legend(fontsize=7)
    return plots.save(fig, outdir, name)


def plot_rates(outdir, name, comparisons, keys):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(keys) + 1.2))
    for i, (lab, cmp_) in enumerate(comparisons):
        r = [cmp_["rates"].get(k, {}).get("ratio") for k in keys]
        e = [cmp_["rates"].get(k, {}).get("err") for k in keys]
        y = np.arange(len(keys)) + 0.15 * (i - (len(comparisons) - 1) / 2)
        ok = np.array([v is not None for v in r], bool)
        ax.errorbar([v for v, k in zip(r, ok) if k], y[ok], xerr=[v for v, k in zip(e, ok) if k], fmt="o", ms=3,
                    color=COLORS[(i + 1) % len(COLORS)], label=lab)
    ax.axvline(1, color="k", lw=0.8)
    ax.set_yticks(np.arange(len(keys)), keys, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("rate per live second, ratio")
    ax.legend(fontsize=7)
    return plots.save(fig, outdir, name)


# ----------------------------------------------------------------------------------------------- driver
def _parse_arm(text):
    m = re.fullmatch(r"([A-Za-z0-9_.-]+)=(.+)", text)
    if not m:
        raise ValueError(f"arm {text!r}: expected NAME=DIR")
    return m.group(1), m.group(2)


def _split(spec):
    name, _, cls = spec.partition(":")
    if cls and cls not in CLASSES:
        raise ValueError(f"{spec}: class must be one of {CLASSES}")
    return name, cls or None


def summary_lines(res):
    lines = ["# source-compare", ""]
    for name, a in res["arms"].items():
        lines.append(f"- {name}: {a['generator']}, {len(a['shards'])} shards, {a['accepted']} events, "
                     f"{a['live_seconds']:.2f} live s")
        for c, f in a["classes"].items():
            lines.append(f"  - {c}: {f['events_hz']:.1f} events/s ({100 * f['event_fraction']:.2f} %), "
                         f"{f['muons_hz']:.1f} muons/s ({100 * f['muon_fraction']:.2f} %)")
    for p in res["pairs"]:
        lines += ["", f"## {p['a']} / {p['b']}", "", "| quantity | A Hz | B Hz | ratio |", "|---|---|---|---|"]
        la, lb = res["summaries"][p["a"]]["live_seconds"], res["summaries"][p["b"]]["live_seconds"]
        for k, v in p["result"]["rates"].items():
            r = "n/a" if v["ratio"] is None else f"{v['ratio']:.4f} ± {v['err']:.4f}"
            lines.append(f"| {k} | {v['a'] / la:.4g} | {v['b'] / lb:.4g} | {r} |")
        lines += ["", "| spectrum | chi2/ndf (p) per live s | shape chi2/ndf (p) |", "|---|---|---|"]
        for k, v in p["result"]["spectra"].items():
            f = lambda c: "n/a" if c is None else f"{c['chi2']:.1f}/{c['ndf']} ({c['p']:.2g})"   # noqa: E731
            lines.append(f"| {k} | {f(v['rate'])} | {f(v['shape'])} |")
    return lines


def run(inputs, outdir, gdml=None, pair=None, plot=None, trk_margin=0.0, **kw):
    if not gdml:
        raise ValueError("source-compare needs --gdml (the world of the runs: CRV sector and tracker volumes)")
    arms = dict(_parse_arm(t) for t in inputs)
    if len(arms) != len(inputs):
        raise ValueError("arm names must be distinct")
    crv_env, trk_env = envelopes(gdml)
    res = {"gdml": os.path.basename(gdml), "trk_margin_mm": trk_margin,
           "crv_envelopes": [e.name for e in crv_env], "tracker_envelope": trk_env.name,
           "arms": {}, "summaries": {}, "pairs": []}
    built = {}
    for name, path in arms.items():
        arm = load_arm(path)
        events, muons = build(arm, crv_env, trk_env, trk_margin)
        built[name] = (arm, events, muons)
        res["arms"][name] = {"generator": arm["generator"], "accepted": arm["accepted"],
                             "live_seconds": arm["live"], "shards": arm["shards"],
                             "type_names": arm["type_names"], "classes": class_fractions(events, muons, arm["live"])}

    def summary(spec):
        if spec not in res["summaries"]:
            name, cls = _split(spec)
            if name not in built:
                raise ValueError(f"{spec}: no arm {name}")
            arm, events, muons = built[name]
            res["summaries"][spec] = summarize(events, muons, arm["live"], cls, arm["type_names"])
        return res["summaries"][spec]

    for name in arms:
        summary(name)
    for a, b in (pair or []):
        res["pairs"].append({"a": a, "b": b, "result": compare(summary(a), summary(b))})
    figures = []
    for text in plot or []:
        group, _, specs = text.partition("=")
        specs = specs.split(",")
        sums = [summary(s) for s in specs]
        first = built[_split(specs[0])[0]]
        names = [first[0]["type_names"][t] for t in first[1]["types"]]
        crv = [e.name for e in crv_env]
        figures.append(plot_grid(outdir, f"{group}_muons.png", [[f"muon_{k}" for k in BINS]], sums, specs))
        figures.append(plot_grid(outdir, f"{group}_crossing.png",
                                 [[f"crossing_{s}_{k}" for k in BINS] for s in crv], sums, specs))
        figures.append(plot_grid(outdir, f"{group}_tagged.png",
                                 [[f"tagged_{n}_{k}" for k in BINS] for n in names], sums, specs))
        figures.append(plot_grid(outdir, f"{group}_multiplicity.png",
                                 [[f"mult_clusters_{n}", f"mult_pulses_{n}"] for n in names], sums, specs))
        figures.append(plot_grid(outdir, f"{group}_tracklike.png",
                                 [[f"tracklike_{k}" for k in BINS], [f"tracklike_tagged_{k}" for k in BINS]],
                                 sums, specs))
        keys = (["events", "muons"] + [f"muons_crossing_{s}" for s in crv]
                + [f"{q}_{n}" for n in names for q in ("events_with_clusters", "clusters", "pulses",
                                                       "one_muon_events_tagged")]
                + ["events_with_any_cluster", "tracklike_muons", "tracklike_tagged_muons"])
        cmps = [(f"{s} / {specs[0]}", compare(summary(s), sums[0])) for s in specs[1:]]
        figures.append(plot_rates(outdir, f"{group}_rates.png", cmps, keys))
    res["figures"] = [os.path.basename(f) for f in figures]
    plots.write_json(outdir, "source_compare.json", res)
    plots.ensure_outdir(outdir)
    with open(os.path.join(outdir, "summary.md"), "w") as fh:
        fh.write("\n".join(summary_lines(res)) + "\n")
    print("\n".join(summary_lines(res)))
    return res
