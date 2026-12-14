"""Field-integration accuracy of the fastsim vacuum steppers against a tight reference and a stock-equivalent one.

Each fastsim stage that carries charged tracks through the magnetic field takes vacuum steps under its own rule (step
length cap, turning cap, sagitta cap) with one integrator (classical RK4, or an exact helix in the field at the step's
helix midpoint). This module measures the position and momentum error those rules make in the field alone (no
material, loss or scattering, so the comparison is deterministic), on the stage's own field bank, against:

* a tight reference: Dormand-Prince 5(4) with per-step error control at REF_EPS (position error <= eps * h, direction
  error <= eps), float64; its own convergence is checked against REF_EPS / 10;
* a stock-equivalent integrator: the same Dormand-Prince 5(4) with Mu2e stock's Geant4 tolerances
  (Offline Mu2eG4/fcl/prolog.fcl physics block: epsilonMin = epsilonMax = 1e-5, deltaChord 0.01 mm, bfieldMaxStep
  20 mm), the direction renormalised at the end of each 20 mm physical step. It models the tolerances, not Geant4's
  code (G4ChordFinder estimates the chord distance from the integrated mid-arc point; here the a-priori curvature
  bound h^2 kappa / 8 at both chord ends is used).

Measured per rule, start state and checkpoint path S: |dx| (mm), the direction error (rad) and p |du| (MeV/c), and the
change of |cos pitch| = |u . B_hat| (positive: toward the field axis, lower p_T / p). Per first step: the local
position and direction error, and the chord distance (distance of the reference mid-arc point from the step's chord:
Geant4's deltaChord quantity). Steps per metre give the cost side. Lanes whose path leaves the field bank are dropped
and counted.

The rules are read from the stage code where it has a constant (stage_rules); the last step before a checkpoint is
shortened to land on it, so a rule is measured over the same path as the reference. float32 runs keep positions in
the stage's own frame (Mu2e frame, or the tracker frame for the tracker) and, for the TS stage, add the RK4 increment
as tsdevice does, so the measured float32 error includes the stage's position rounding.

CLI (one stage per process):
  python3 -m beamfastsim.fieldaccuracy --stage ts --ts-config CFG --offline-root ROOT --maps-dir MAPS \
      --states reference.npz --out ts.json [--n 4000] [--dtypes float64,float32]
  python3 -m beamfastsim.fieldaccuracy --stage ce --maps DSMap.header TSdMap.header --stops stops.npz \
      --p 104.97 --out ce.json
Stages: ts (W1 TS stage: fixed, long, sagitta), ds (W1 DS stage), ce / dio (W2-W4 conversion-electron chain),
tracker (W2-W4 straw tracker), stagec (W10 cosmic DS-region stage). Start states: --states NPZ [--prefix crossing_]
(x, p vectors, pdg), --stops NPZ (positions; isotropic leptons of --p), or --disk (synthetic).
"""
import argparse
import json
import math
import sys
import time
from typing import NamedTuple, Optional

import numpy as np

import jax
import jax.numpy as jnp
from jax import lax

from hepsimkernels import ehelix_jax as HJ, field_jax as FJ

jax.config.update("jax_enable_x64", True)

K = HJ.K                        # MeV/c per (T mm)

# Mu2e stock Geant4 field-integration settings (Offline Mu2eG4/fcl/prolog.fcl, physics block, at Offline main
# 4919e544: epsilonMin/epsilonMax l.107-108, deltaOneStep/deltaIntersection l.109-110, deltaChord l.111, stepMinimum
# l.112, bfieldMaxStep l.114; applied in Mu2eG4/src/Mu2eWorld.cc, the step limit on the PS/TS/DS vacua, tracker,
# stopping and production targets, MBS and calorimeter vacuum volumes). Production's FCLs set none of them.
STOCK_EPS = 1.0e-5
STOCK_DELTA_CHORD_MM = 0.01
STOCK_MAX_STEP_MM = 20.0

REF_EPS = 1.0e-10               # reference tolerance (its convergence is checked at REF_EPS / 10)
H_MIN = 1.0e-6                  # mm: an adaptive step this short is accepted whatever its error
MAX_ITER = 2_000_000

# Dormand-Prince 5(4) tableau
_C = (0.0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1.0, 1.0)
_A = ((),
      (1 / 5,),
      (3 / 40, 9 / 40),
      (44 / 45, -56 / 15, 32 / 9),
      (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
      (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656),
      (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84))
_B5 = (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0.0)
_B4 = (5179 / 57600, 0.0, 7571 / 16695, 393 / 640, -92097 / 339200, 187 / 2100, 1 / 40)
_E = tuple(a - b for a, b in zip(_B5, _B4))


class Rule(NamedTuple):
    """One fastsim vacuum step rule: h = min(h_max, turn R, sqrt(8 R sagitta)), R = p / (K |B|) at the step start,
    or the fallback step min(fallback, fallback_turn R) where that is not longer. Vacuum and field only: the stages'
    material, wall, plane and decay shortenings, and stage C's grid-cell reach cap (up to ~16x shorter in dense
    regions), are not modelled, so a rule's steps are the longest the stage takes in vacuum."""
    name: str
    stage: str
    integrator: str                 # "rk4" (hepsimkernels.ehelix_jax.rk4) or "helix_mid" (helix in the midpoint field)
    h_max: float                    # mm
    turn: Optional[float] = None    # cap h <= turn * R; None: no turning cap
    sagitta: Optional[float] = None  # mm: cap h <= sqrt(8 R sagitta); None: no sagitta cap
    relative: bool = False          # float32: add the RK4 increment to the position (tsdevice), else the end point
    fallback: Optional[float] = None  # mm: a rule step not longer than the fallback step takes the fallback step
                                      # (tsdevice takes the vacuum trial only where it is longer than its fixed step)
    fallback_turn: Optional[float] = None  # the fallback step's turning cap (fallback_turn R)


class Frame(NamedTuple):
    """Where a stage keeps positions in float32: Mu2e frame (origin 0) or a detector frame (the tracker origin)."""
    origin: tuple = (0.0, 0.0, 0.0)


def stage_rules(stage):
    """(rules, frame) of a stage, the constants read from the stage code."""
    if stage == "ts":
        from . import tsdevice
        s = tsdevice.Settings()
        # tsdevice: the fixed step is min(step_mm, 0.1 R) (make_ts_step); the vacuum trial min(20, 0.1 R,
        # sqrt(8 R vacuum_chord_mm)) replaces it where longer. ts_long is the TS default (ts_vacuum_step=long);
        # ts_sagitta drops the trial's 0.1 R cap
        fix = dict(relative=True, fallback=s.step_mm, fallback_turn=0.1)
        return ([Rule("ts_fixed", stage, "rk4", s.step_mm, 0.1, relative=True),
                 Rule("ts_long", stage, "rk4", s.vacuum_step_mm, s.vacuum_turn_cap, s.vacuum_chord_mm, **fix),
                 Rule("ts_sagitta", stage, "rk4", s.vacuum_step_mm, None, s.vacuum_chord_mm, **fix)], Frame())
    if stage == "ds":
        from . import transport
        return [Rule("ds_fixed", stage, "rk4", transport.Params().ds)], Frame()
    if stage in ("ce", "dio"):
        import inspect
        from . import cechain_jax
        h = inspect.signature(cechain_jax.transport).parameters["h"].default
        return [Rule("cechain", stage, "helix_mid", float(h))], Frame()
    if stage == "tracker":
        import inspect
        from trkfastsim.sim import fieldsteps_jax
        from . import cetracker
        par = inspect.signature(fieldsteps_jax.Tracker.__init__).parameters
        return ([Rule("tracker", stage, "helix_mid", float(par["chord_mm"].default), None,
                      float(par["sagitta_mm"].default))], Frame(tuple(cetracker.ORIGIN)))
    if stage == "stagec":
        from cosmicfastsim import stagec_jax
        s = stagec_jax.Settings()
        return [Rule("stagec", stage, "rk4", s.step_mm, 0.1, s.chord_mm)], Frame()
    raise ValueError(f"unknown stage {stage}")


class Shifted:
    """A field bank read at x + origin (positions kept in a detector frame)."""

    def __init__(self, bank, origin):
        self.bank, self.origin = bank, origin

    def evaluate(self, x):
        return self.bank.evaluate(x + jnp.asarray(self.origin, x.dtype))


def _field(field, x):
    b, ok = HJ.evaluate(field, x)
    return b, (jnp.ones(x.shape[0], bool) if ok is None else ok)


# ------------------------------------------------------------------------------------- fastsim rules

def rule_h(rule, b, p):
    """The rule's step length per lane from the field b (n, 3) at the start and momentum p (n,)."""
    bm = jnp.linalg.norm(b, axis=1)
    big = jnp.asarray(1e30, b.dtype)
    R = jnp.where(bm > 0, p / jnp.maximum(K * bm, 1e-30), big)
    h = jnp.full(p.shape, rule.h_max, b.dtype)
    if rule.turn is not None:
        h = jnp.minimum(h, rule.turn * R)
    if rule.sagitta is not None:
        h = jnp.minimum(h, jnp.sqrt(8 * R * rule.sagitta))
    if rule.fallback is not None:
        hf = jnp.full(p.shape, rule.fallback, b.dtype)
        if rule.fallback_turn is not None:
            hf = jnp.minimum(hf, rule.fallback_turn * R)
        h = jnp.where(h > hf, h, hf)
    return h


def rule_step(rule, field, x, u, p, q, h):
    """One step of the rule's integrator of length h: (end point, unit direction, covered)."""
    if rule.integrator == "rk4":
        b0, ok0 = _field(field, x)
        rel = rule.relative and x.dtype == jnp.float32
        xn, un, ok = HJ.rk4(field, x, u, K * q / p, h, b0, rel)
        ok = ok0 if ok is None else ok0 & ok
        return (x + xn if rel else xn), un, ok
    if rule.integrator == "helix_mid":
        b0, ok0 = _field(field, x)
        xm, _ = HJ.helix(x, u, p, q, b0, 0.5 * h)
        bm, okm = _field(field, xm)
        xn, un = HJ.helix(x, u, p, q, bm, h)
        _, ok1 = _field(field, xn)
        return xn, un, ok0 & okm & ok1
    raise ValueError(rule.integrator)


S_TOL = 1.0e-6                  # mm: a rule lane this close to its checkpoint path has reached it


def run_rule(rule, field, x, u, p, q, s_to, max_steps=10_000_000):
    """Carry every lane with the rule to its path s_to (n,): (x, u, covered, steps). The last step is shortened to land
    on s_to. The path is accumulated in float64 whatever the stage dtype (the bookkeeping is the harness's, not the
    stage's), the step itself is taken in the dtype of x."""
    n = x.shape[0]
    dt = x.dtype
    s_to = jnp.asarray(s_to, jnp.float64)

    def cond(c):
        x_, u_, s, ok, k, it = c
        return jnp.any(ok & (s < s_to - S_TOL)) & (it < max_steps)

    def body(c):
        x_, u_, s, ok, k, it = c
        live = ok & (s < s_to - S_TOL)
        b, _ = _field(field, x_)
        h = jnp.minimum(rule_h(rule, b, p), (s_to - s).astype(dt))
        h = jnp.where(live, h, 0.0)
        xn, un, okn = rule_step(rule, field, x_, u_, p, q, h)
        pick = live[:, None]
        return (jnp.where(pick, xn, x_), jnp.where(pick, un, u_), jnp.where(live, s + h.astype(jnp.float64), s),
                ok & (~live | okn), k + live, it + 1)

    z = jnp.zeros(n, jnp.float64)
    x, u, s, ok, k, _ = lax.while_loop(cond, body, (x, u, z, jnp.ones(n, bool), jnp.zeros(n, jnp.int64), 0))
    return x, u, ok & (s >= s_to - S_TOL), k


# ------------------------------------------------------------------------------------- Dormand-Prince 5(4)

def _rhs(field, x, u, kq):
    b, ok = _field(field, x)
    return u, kq[:, None] * jnp.cross(u, b), ok


def dp45_step(field, x, u, kq, h):
    """One Dormand-Prince 5(4) step of length h (n,): 5th-order (x, u), the embedded error (|dx|, |du|), covered."""
    hc = h[:, None]
    kx, ku, oks = [], [], jnp.ones(x.shape[0], bool)
    for i in range(7):
        xi, ui = x, u
        for j, a in enumerate(_A[i]):
            if a != 0.0:
                xi = xi + hc * a * kx[j]
                ui = ui + hc * a * ku[j]
        fx, fu, ok = _rhs(field, xi, ui, kq)
        kx.append(fx), ku.append(fu)
        oks = oks & ok
    xn = x + hc * sum(b * k for b, k in zip(_B5, kx) if b != 0.0)
    un = u + hc * sum(b * k for b, k in zip(_B5, ku) if b != 0.0)
    ex = hc * sum(e * k for e, k in zip(_E, kx) if e != 0.0)
    eu = hc * sum(e * k for e, k in zip(_E, ku) if e != 0.0)
    return xn, un, jnp.linalg.norm(ex, axis=1), jnp.linalg.norm(eu, axis=1), oks


def _curvature(field, x, u, kq):
    b, _ = _field(field, x)
    return jnp.abs(kq) * jnp.linalg.norm(jnp.cross(u, b), axis=1)


def run_dp45(field, x, u, p, q, s_to, eps, chord=None, phys=None, h0=1.0, max_iter=MAX_ITER):
    """Adaptive Dormand-Prince 5(4) to the path s_to (n,) per lane, float64: (x, u, covered, accepted steps).

    eps: per-step tolerance (position error <= eps h, direction error <= eps, as Geant4's G4MagInt_Driver).
    chord: largest chord distance h^2 kappa / 8 (mm), kappa the curvature at both ends of the step (Geant4 deltaChord);
    None for none. phys: physical step length (mm) at whose end the direction is renormalised and no step crosses it
    (Geant4 G4UserLimits step + G4Transportation), None for none."""
    n = x.shape[0]
    kq = K * q / p
    dt = x.dtype

    def cond(c):
        return jnp.any(c[4] & (c[2] < s_to)) & (c[7] < max_iter)

    def body(c):
        x_, u_, s, h, ok, left, k, it = c
        live = ok & (s < s_to)
        hh = jnp.minimum(h, s_to - s)
        if phys is not None:
            hh = jnp.minimum(hh, left)
        if chord is not None:
            k0 = _curvature(field, x_, u_, kq)
            hh = jnp.minimum(hh, jnp.sqrt(8 * chord / jnp.maximum(k0, 1e-30)))
        hh = jnp.maximum(jnp.where(live, hh, 1.0), H_MIN)
        hh = jnp.minimum(hh, jnp.maximum(s_to - s, 0.0))
        xn, un, ex, eu, okn = dp45_step(field, x_, u_, kq, hh)
        ratio = jnp.maximum(ex / (eps * jnp.maximum(hh, 1e-300)), eu / eps)
        good = (ratio <= 1.0) | (hh <= H_MIN)
        if chord is not None:
            kmax = jnp.maximum(k0, _curvature(field, xn, un, kq))
            cbad = hh * hh * kmax / 8 > chord * (1 + 1e-9)
            good = good & (~cbad | (hh <= H_MIN))
        # a trial whose stage points leave the bank is a rejection (a shorter step may stay inside); the lane ends
        # only when a minimal step still leaves it
        good = good & okn
        out = live & ~okn & (hh <= H_MIN)
        acc = live & good
        s2 = jnp.where(acc, s + hh, s)
        left2 = jnp.where(acc, left - hh, left) if phys is not None else left
        un2 = un
        if phys is not None:
            end = acc & (left2 <= 1e-12)
            un2 = jnp.where(end[:, None], un / jnp.linalg.norm(un, axis=1, keepdims=True), un)
            left2 = jnp.where(end, phys, left2)
        fac = jnp.clip(0.9 * jnp.power(jnp.maximum(ratio, 1e-30), -0.2), 0.2, 5.0)
        h2 = jnp.where(live, hh * fac, h)
        if chord is not None:
            h2 = jnp.where(live & ~good & cbad, jnp.sqrt(8 * chord / jnp.maximum(kmax, 1e-30)) * 0.999, h2)
        h2 = jnp.where(live & ~okn, 0.5 * hh, h2)
        pick = acc[:, None]
        return (jnp.where(pick, xn, x_), jnp.where(pick, un2, u_), s2, h2,
                ok & ~out, left2, k + acc, it + 1)

    z = jnp.zeros(n, dt)
    init = (x, u, z, jnp.full(n, h0, dt), jnp.ones(n, bool),
            jnp.full(n, phys if phys is not None else 0.0, dt), jnp.zeros(n, jnp.int64), 0)
    x, u, s, h, ok, left, k, it = lax.while_loop(cond, body, init)
    return x, u, ok & (s >= s_to), k


def stock_equivalent(field, x, u, p, q, s_to):
    """Mu2e stock's Geant4 tolerances on the Dormand-Prince 5(4) driver (module docstring). Each segment starts with
    a full physical step as its trial, as Geant4 proposes the step limit and lets the chord finder cut it."""
    return run_dp45(field, x, u, p, q, s_to, STOCK_EPS, chord=STOCK_DELTA_CHORD_MM, phys=STOCK_MAX_STEP_MM,
                    h0=STOCK_MAX_STEP_MM)


def stock_first_chord(field, x, u, p, q):
    """The stock-equivalent first chord from (x, u): its length min(20 mm, sqrt(8 deltaChord / kappa)), shortened
    until the Dormand-Prince error test passes, and its single-step end (x, u)."""
    kq = K * q / p
    k0 = _curvature(field, x, u, kq)
    h = jnp.minimum(STOCK_MAX_STEP_MM, jnp.sqrt(8 * STOCK_DELTA_CHORD_MM / jnp.maximum(k0, 1e-30)))
    for _ in range(60):
        xn, un, ex, eu, _ = dp45_step(field, x, u, kq, h)
        bad = jnp.maximum(ex / (STOCK_EPS * h), eu / STOCK_EPS) > 1
        if not bool(jnp.any(bad)):
            break
        h = jnp.where(bad, 0.5 * h, h)
    return h, xn, un


def reference(field, x, u, p, q, s_to, eps=REF_EPS):
    return run_dp45(field, x, u, p, q, s_to, eps)


# ------------------------------------------------------------------------------------- metrics

def _angle(a, b):
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), np.sum(a * b, axis=1))


def _stats(v):
    v = np.asarray(v, float)
    if v.size == 0:
        return {"n": 0}
    return {"n": int(v.size), "median": float(np.median(v)), "p90": float(np.quantile(v, 0.9)),
            "p99": float(np.quantile(v, 0.99)), "max": float(np.max(v))}


def _signed(v):
    v = np.asarray(v, float)
    if v.size < 2:
        return {"n": int(v.size)}
    return {"n": int(v.size), "mean": float(np.mean(v)), "sem": float(np.std(v, ddof=1) / math.sqrt(v.size)),
            "p01": float(np.quantile(v, 0.01)), "p99": float(np.quantile(v, 0.99))}


def compare(xr, ur, xs, us, p, bhat):
    """Errors of (xs, us) against the reference (xr, ur) (float64 NumPy, Mu2e frame): dict of arrays."""
    dx = np.linalg.norm(xs - xr, axis=1)
    da = _angle(us, ur)
    usn = us / np.linalg.norm(us, axis=1, keepdims=True)
    urn = ur / np.linalg.norm(ur, axis=1, keepdims=True)
    # change of |cos pitch| = |u . B_hat|: positive is a drift toward the field axis (lower p_T / p), whichever way
    # along B the lane runs (a signed u . B_hat would cancel over isotropic samples)
    dpitch = np.abs(np.sum(usn * bhat, axis=1)) - np.abs(np.sum(urn * bhat, axis=1))
    return {"dx_mm": dx, "dang_rad": da, "dp_mev": p * da, "dcos_pitch": dpitch}


def radius_bins(R):
    """Bins of the start bending radius R = p / (K |B|) (mm): the slow, strongly bent lanes apart."""
    edges = (0.0, 10.0, 30.0, 100.0, 300.0, 1000.0, np.inf)
    return [((lo, hi), (R >= lo) & (R < hi)) for lo, hi in zip(edges[:-1], edges[1:])]


def _h(x):
    return np.asarray(x, np.float64)


def measure(stage, bank64, bank32, states, checkpoints, dtypes=("float64", "float32"), check_ref=True, log=print):
    """Errors of each stage rule and of the stock-equivalent integrator against the reference at each checkpoint path,
    plus the first-step (local) errors. bank64 / bank32: the stage's field bank in float64 / float32 (Mu2e frame).
    states: dict x (n, 3) mm Mu2e frame, u (n, 3), p (n,), q (n,). Returns a JSON-ready dict."""
    rules, frame = stage_rules(stage)
    org = np.asarray(frame.origin, float)
    x0, u0 = _h(states["x"]), _h(states["u"])
    u0 = u0 / np.linalg.norm(u0, axis=1, keepdims=True)
    p, q = _h(states["p"]), _h(states["q"])
    n = len(p)
    J = lambda a: jnp.asarray(a, jnp.float64)                                   # noqa: E731
    b0 = _h(bank64.evaluate(J(x0))[0])
    R = p / np.maximum(K * np.linalg.norm(b0, axis=1), 1e-30)
    out = {"stage": stage, "n_states": n, "checkpoints_mm": list(checkpoints), "frame_origin_mm": org.tolist(),
           "stock": {"epsilon": STOCK_EPS, "delta_chord_mm": STOCK_DELTA_CHORD_MM, "max_step_mm": STOCK_MAX_STEP_MM},
           "ref_eps": REF_EPS, "rules": [r._asdict() for r in rules], "radius_mm": _stats(R),
           "momentum_mev": _stats(p), "results": {}}

    # reference: sequential checkpoints (and its convergence check at REF_EPS / 10)
    t0 = time.time()
    refs, xr, ur, okr = [], J(x0), J(u0), jnp.ones(n, bool)
    refc, okc = [], jnp.ones(n, bool)
    xc, uc = J(x0), J(u0)
    s_prev = 0.0
    for S in checkpoints:
        seg = jnp.full(n, S - s_prev, jnp.float64)
        xr, ur, ok, _ = reference(bank64, xr, ur, J(p), J(q), seg)
        okr = okr & ok
        if check_ref:
            xc, uc, okn, _ = reference(bank64, xc, uc, J(p), J(q), seg, eps=REF_EPS / 10)
            okc = okc & okn
            refc.append((compare(_h(xc), _h(uc), _h(xr), _h(ur), p, np.zeros((n, 3))), _h(okc & okr).astype(bool)))
        b = _h(bank64.evaluate(xr)[0])
        refs.append((_h(xr), _h(ur), _h(okr), b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-30)))
        s_prev = S
    out["reference_s"] = time.time() - t0
    if check_ref:
        out["reference_convergence"] = [{"S_mm": S, "n": int(m.sum()), "dx_mm": _stats(c["dx_mm"][m]),
                                         "dang_rad": _stats(c["dang_rad"][m])}
                                        for S, (c, m) in zip(checkpoints, refc)]
    log(f"{stage}: reference {out['reference_s']:.1f} s, covered at the last checkpoint "
        f"{int(refs[-1][2].sum())} / {n}")

    def record(name, dtype, xs_all, us_all, oks, steps, first):
        res = {"dtype": dtype, "checkpoints": [], "first_step": first}
        for i, S in enumerate(checkpoints):
            xr_, ur_, ok_, bh = refs[i]
            m = ok_.astype(bool) & oks[i]
            c = compare(xr_[m], ur_[m], xs_all[i][m], us_all[i][m], p[m], bh[m])
            row = {"S_mm": S, "n": int(m.sum()), "dropped": int(n - m.sum()),
                   "steps_per_m": _stats(1000.0 * steps[i][m] / S),
                   "dx_mm": _stats(c["dx_mm"]), "dang_rad": _stats(c["dang_rad"]), "dp_mev": _stats(c["dp_mev"]),
                   "dcos_pitch": _signed(c["dcos_pitch"]), "by_radius": []}
            for (lo, hi), sel in radius_bins(R):
                ms = sel[m]
                if ms.sum() == 0:
                    continue
                row["by_radius"].append({"R_mm": [lo, None if hi == np.inf else hi], "n": int(ms.sum()),
                                         "dx_mm": _stats(c["dx_mm"][ms]), "dang_rad": _stats(c["dang_rad"][ms]),
                                         "dcos_pitch": _signed(c["dcos_pitch"][ms]),
                                         "steps_per_m": _stats(1000.0 * steps[i][m][ms] / S)})
            res["checkpoints"].append(row)
        out["results"][f"{name}:{dtype}"] = res
        last = res["checkpoints"][-1]
        log(f"  {name:12s} {dtype}: S {checkpoints[-1]} mm  dx p90 {last['dx_mm'].get('p90', float('nan')):.3g} mm"
            f"  dang p90 {last['dang_rad'].get('p90', float('nan')):.3g} rad"
            f"  dcos_pitch {last['dcos_pitch'].get('mean', float('nan')):+.3g}"
            f" +- {last['dcos_pitch'].get('sem', 0):.2g}"
            f"  steps/m med {last['steps_per_m'].get('median', float('nan')):.3g}")

    def first_step(h, xs, us):
        """Local error of one step of length h (n,) and the chord distance of its reference arc."""
        xm, _, okm, _ = reference(bank64, J(x0), J(u0), J(p), J(q), J(0.5 * h))
        xe, ue, oke, _ = reference(bank64, J(x0), J(u0), J(p), J(q), J(h))
        xm, xe, ue = _h(xm), _h(xe), _h(ue)
        cv = xs - x0
        L = np.maximum(np.linalg.norm(cv, axis=1), 1e-300)
        d = xm - x0
        chord = np.linalg.norm(d - (np.sum(d * cv, axis=1) / L)[:, None] * (cv / L[:, None]), axis=1)
        m = _h(okm).astype(bool) & _h(oke).astype(bool)
        return {"h_mm": _stats(h[m]), "chord_distance_mm": _stats(chord[m]),
                "local_dx_mm": _stats(np.linalg.norm(xs - xe, axis=1)[m]), "local_dang_rad": _stats(_angle(us, ue)[m]),
                "by_radius": [{"R_mm": [lo, None if hi == np.inf else hi], "n": int((sel & m).sum()),
                               "h_mm": _stats(h[sel & m]), "chord_distance_mm": _stats(chord[sel & m]),
                               "local_dx_mm": _stats(np.linalg.norm(xs - xe, axis=1)[sel & m])}
                              for (lo, hi), sel in radius_bins(R) if (sel & m).any()]}

    # stock-equivalent (float64, Mu2e frame)
    t0 = time.time()
    xs, us, ok, steps = J(x0), J(u0), jnp.ones(n, bool), np.zeros(n)
    xa, ua, oka, sa = [], [], [], []
    s_prev = 0.0
    for S in checkpoints:
        xs, us, okn, k = stock_equivalent(bank64, xs, us, J(p), J(q), jnp.full(n, S - s_prev, jnp.float64))
        ok = ok & okn
        steps = steps + _h(k)
        xa.append(_h(xs)), ua.append(_h(us)), oka.append(_h(ok).astype(bool)), sa.append(steps.copy())
        s_prev = S
    # its first chord from the start: one Dormand-Prince step at the chord / error limit
    h1, xf, uf = stock_first_chord(bank64, J(x0), J(u0), J(p), J(q))
    record("stock_equiv", "float64", xa, ua, oka, sa, first_step(_h(h1), _h(xf), _h(uf)))
    out["results"]["stock_equiv:float64"]["seconds"] = time.time() - t0

    for dtype in dtypes:
        dt = jnp.float64 if dtype == "float64" else jnp.float32
        bank = bank64 if dtype == "float64" else bank32
        fld = Shifted(bank, org) if np.any(org != 0) else bank
        for rule in rules:
            t0 = time.time()
            xs = jnp.asarray(x0 - org, dt)
            us, P, Q = jnp.asarray(u0, dt), jnp.asarray(p, dt), jnp.asarray(q, dt)
            ok, steps = np.ones(n, bool), np.zeros(n)
            xa, ua, oka, sa = [], [], [], []
            s_prev = 0.0
            for S in checkpoints:
                xs, us, okn, k = run_rule(rule, fld, xs, us, P, Q, jnp.full(n, S - s_prev, jnp.float64))
                ok = ok & _h(okn).astype(bool)
                steps = steps + _h(k)
                xa.append(_h(xs) + org), ua.append(_h(us)), oka.append(ok.copy()), sa.append(steps.copy())
                s_prev = S
            b = _h(bank64.evaluate(J(x0))[0])
            h1 = np.minimum(_h(rule_h(rule, J(b), J(p))), checkpoints[0])
            x1, u1, _ = rule_step(rule, fld, jnp.asarray(x0 - org, dt), jnp.asarray(u0, dt), P, Q, jnp.asarray(h1, dt))
            x1 = _h(x1) + org
            record(rule.name, dtype, xa, ua, oka, sa, first_step(h1, x1, _h(u1)))
            out["results"][f"{rule.name}:{dtype}"]["seconds"] = time.time() - t0
    return out


# ------------------------------------------------------------------------------------- start states

def charge_of(pdg):
    """Charge of muons/electrons (-sign(pdg)) and pions (sign(pdg)), as tsdevice._charge."""
    pdg = np.asarray(pdg)
    return np.where(np.abs(pdg) == 211, np.sign(pdg), -np.sign(pdg)).astype(float)


def states_from_npz(path, prefix="", n=None, seed=1, pdgs=None):
    with np.load(path) as d:
        x, pv, pdg = d[prefix + "x"], d[prefix + "p"], d[prefix + "pdg"]
    keep = np.ones(len(pdg), bool) if pdgs is None else np.isin(pdg, pdgs)
    keep &= np.linalg.norm(pv, axis=1) > 0
    idx = np.flatnonzero(keep)
    if n is not None and n < idx.size:
        idx = np.sort(np.random.default_rng(seed).choice(idx, n, replace=False))
    pm = np.linalg.norm(pv[idx], axis=1)
    return {"x": x[idx].astype(float), "u": pv[idx] / pm[:, None], "p": pm, "q": charge_of(pdg[idx])}


def isotropic(rng, n):
    c = rng.uniform(-1, 1, n)
    ph = rng.uniform(0, 2 * np.pi, n)
    s = np.sqrt(1 - c * c)
    return np.stack([s * np.cos(ph), s * np.sin(ph), c], 1)


def states_from_stops(path, p_lo, p_hi, n=None, seed=1, q=-1.0):
    """Isotropic leptons of momentum uniform in [p_lo, p_hi] at stop positions (key x) of an NPZ."""
    with np.load(path) as d:
        x = d["x"].astype(float)
    rng = np.random.default_rng(seed)
    if n is not None and n < len(x):
        x = x[np.sort(rng.choice(len(x), n, replace=False))]
    m = len(x)
    return {"x": x, "u": isotropic(rng, m), "p": rng.uniform(p_lo, p_hi, m), "q": np.full(m, float(q))}


def states_disk(center, radius, p_lo, p_hi, cos_lo, cos_hi, axis=(0.0, 0.0, 1.0), n=4000, seed=1, q=-1.0,
                log_p=False):
    """Synthetic start states: positions uniform in a disk (normal z) about center, momentum uniform (or log-uniform)
    in [p_lo, p_hi], direction with cos(angle to axis) uniform in [cos_lo, cos_hi] and uniform azimuth."""
    rng = np.random.default_rng(seed)
    r = radius * np.sqrt(rng.uniform(0, 1, n))
    a = rng.uniform(0, 2 * np.pi, n)
    x = np.asarray(center, float) + np.stack([r * np.cos(a), r * np.sin(a), np.zeros(n)], 1)
    ax = np.asarray(axis, float) / np.linalg.norm(axis)
    e1 = np.cross(ax, [1.0, 0.0, 0.0] if abs(ax[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(ax, e1)
    c = rng.uniform(cos_lo, cos_hi, n)
    s = np.sqrt(1 - c * c)
    ph = rng.uniform(0, 2 * np.pi, n)
    u = c[:, None] * ax + (s * np.cos(ph))[:, None] * e1 + (s * np.sin(ph))[:, None] * e2
    p = np.exp(rng.uniform(np.log(p_lo), np.log(p_hi), n)) if log_p else rng.uniform(p_lo, p_hi, n)
    return {"x": x, "u": u, "p": p, "q": np.full(n, float(q))}


# ------------------------------------------------------------------------------------- CLI

DEFAULT_CHECKPOINTS = {"ts": (100.0, 300.0, 1000.0, 3000.0, 10000.0), "ds": (100.0, 300.0, 1000.0, 3000.0),
                       "ce": (300.0, 1000.0, 3000.0, 6000.0), "dio": (300.0, 1000.0, 3000.0, 6000.0),
                       "tracker": (100.0, 300.0, 1000.0, 3000.0), "stagec": (300.0, 1000.0, 3000.0)}


def _floats(s):
    return [float(v) for v in s.split(",")]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python3 -m beamfastsim.fieldaccuracy", description=__doc__.split("\n")[0])
    ap.add_argument("--stage", required=True, choices=sorted(DEFAULT_CHECKPOINTS))
    ap.add_argument("--ts-config", help="Mu2e field config (bfield.innerMaps/outerMaps), as tsdevice --field-config")
    ap.add_argument("--offline-root")
    ap.add_argument("--maps-dir")
    ap.add_argument("--maps", nargs="+", help="G4BL headers in precedence order (else --ts-config)")
    ap.add_argument("--states", help="NPZ with <prefix>x, <prefix>p (vectors), <prefix>pdg")
    ap.add_argument("--prefix", default="")
    ap.add_argument("--pdg", type=int, nargs="*", help="keep these pdg codes of --states")
    ap.add_argument("--stops", help="NPZ with stop positions x: isotropic leptons of --p")
    ap.add_argument("--p", type=_floats, default=[104.97], help="momentum or lo,hi [MeV/c] for --stops / --disk")
    ap.add_argument("--charge", type=float, default=-1.0)
    ap.add_argument("--disk", type=_floats, help="cx,cy,cz,radius: synthetic start positions")
    ap.add_argument("--cos", type=_floats, default=[-1.0, 1.0], help="lo,hi of cos(angle to --axis) for --disk")
    ap.add_argument("--axis", type=_floats, default=[0.0, 0.0, 1.0])
    ap.add_argument("--log-p", action="store_true")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--checkpoints", type=_floats)
    ap.add_argument("--dtypes", default="float64,float32")
    ap.add_argument("--no-ref-check", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    plo, phi = (a.p[0], a.p[0]) if len(a.p) == 1 else (a.p[0], a.p[1])
    if a.states:
        st = states_from_npz(a.states, a.prefix, a.n, a.seed, a.pdg)
    elif a.stops:
        st = states_from_stops(a.stops, plo, phi, a.n, a.seed, a.charge)
    elif a.disk:
        st = states_disk(a.disk[:3], a.disk[3], plo, phi, a.cos[0], a.cos[1], a.axis, a.n, a.seed, a.charge,
                         a.log_p)
    else:
        ap.error("give --states, --stops or --disk")
    if a.maps:
        b64 = FJ.FieldBank.from_g4bl(a.maps, 1.0, jnp.float64)
        b32 = FJ.FieldBank.from_g4bl(a.maps, 1.0, jnp.float32)
    else:
        from pathlib import Path
        from . import simpleconfig, tsdevice
        par = simpleconfig.read(str(a.ts_config), str(a.offline_root))
        hdrs = [Path(a.maps_dir) / Path(m).name for m in par["bfield.innerMaps"] + par["bfield.outerMaps"]]
        b64 = tsdevice.DeviceField.from_g4bl(hdrs, par["bfield.scaleFactor"], jnp.float64)
        b32 = tsdevice.DeviceField.from_g4bl(hdrs, par["bfield.scaleFactor"], jnp.float32)
    t0 = time.time()
    res = measure(a.stage, b64, b32, st, tuple(a.checkpoints or DEFAULT_CHECKPOINTS[a.stage]),
                  tuple(a.dtypes.split(",")), check_ref=not a.no_ref_check,
                  log=lambda m: print(m, flush=True))
    res["seconds"] = time.time() - t0
    res["argv"] = [x for x in (argv if argv is not None else sys.argv[1:])]
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"wrote {a.out} ({res['seconds']:.0f} s)")


if __name__ == "__main__":
    main()
