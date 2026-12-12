"""ptgt_chain.decay against a frozen copy of the decay code it had before the move to hepsimkernels.decays.

The functions below are the in-tree ptgt_chain code of mu2e-fastsim main b833ae8f (two-body and m12^2-uniform
three-body decays at rest, the isotropic draw, the boost and the decay loop), renamed with a _main suffix and
otherwise verbatim. A mixed batch of pi+-, K+- (every channel), protons and muons at one seed must give the same
daughters, bit for bit: ptgt_chain keeps its draws through hepsimkernels' legacy_m12sq three-body sampling.
"""
import numpy as np

from beamfastsim import ptgt_chain as C


def _two_body_main(M, m1, m2, n, rng):
    pst = np.sqrt(max((M ** 2 - (m1 + m2) ** 2) * (M ** 2 - (m1 - m2) ** 2), 0.0)) / (2 * M)
    d = _iso_main(n, rng) * pst
    return np.stack([d, -d], axis=1)


def _three_body_main(M, ms, n, rng):
    m1, m2, m3 = ms
    out = np.zeros((n, 3, 3))
    todo = np.arange(n)
    while todo.size:
        k = todo.size
        lo, hi = (m1 + m2) ** 2, (M - m3) ** 2
        m12 = np.sqrt(lo + (hi - lo) * rng.random(k))
        q = np.sqrt(np.maximum((m12 ** 2 - (m1 + m2) ** 2) * (m12 ** 2 - (m1 - m2) ** 2), 0)) / (2 * m12)
        p3 = np.sqrt(np.maximum((M ** 2 - (m12 + m3) ** 2) * (M ** 2 - (m12 - m3) ** 2), 0)) / (2 * M)
        pmax = np.sqrt(((M ** 2 - (m1 + m2 + m3) ** 2) * (M ** 2 - (m1 + m2 - m3) ** 2)) ) / (2 * M) + 1e-12
        qmax = np.sqrt(((M - m3) ** 2 - (m1 + m2) ** 2) * ((M - m3) ** 2 - (m1 - m2) ** 2)) / (2 * (M - m3)) + 1e-12
        ok = rng.random(k) < (q * p3) / (qmax * pmax)
        i = todo[ok]
        m12, q, p3 = m12[ok], q[ok], p3[ok]
        kk = i.size
        d3 = _iso_main(kk, rng)
        P3 = d3 * p3[:, None]
        dq = _iso_main(kk, rng)
        e1 = np.sqrt(q ** 2 + m1 ** 2)
        e2 = np.sqrt(q ** 2 + m2 ** 2)
        P12 = -P3
        E12 = np.sqrt(m12 ** 2 + p3 ** 2)
        for j, (e, pv) in enumerate(((e1, dq * q[:, None]), (e2, -dq * q[:, None]))):
            out[i, j] = _boost_main(e, pv, P12, E12, m12)
        out[i, 2] = P3
        todo = todo[~ok]
    return out


def _iso_main(n, rng):
    c = 2 * rng.random(n) - 1
    s = np.sqrt(1 - c * c)
    ph = 2 * np.pi * rng.random(n)
    return np.stack([s * np.cos(ph), s * np.sin(ph), c], 1)


def _boost_main(e, pv, P, E, M):
    b = P / E[:, None]
    g = E / M
    bp = np.sum(b * pv, axis=1)
    b2 = np.sum(b * b, axis=1)
    coef = np.where(b2 > 0, (g - 1) * bp / np.where(b2 > 0, b2, 1.0), 0.0) + g * e
    return pv + coef[:, None] * b


def _decay_main(pdg, x, u, p, t, rng):
    MASS, RECORD, K_CHANNELS = C.MASS, C.RECORD, C.K_CHANNELS
    out = dict(pdg=[], x=[], u=[], p=[], t=[], parent=[])
    m0 = C.mass(pdg)
    E = np.hypot(p, m0)
    P = u * p[:, None]

    def emit(idx, codes, moms):
        for j, c in enumerate(codes):
            if c not in RECORD and abs(c) not in (211, 321):
                continue
            pv = _boost_main(np.hypot(np.linalg.norm(moms[:, j], axis=1), MASS[c]), moms[:, j], P[idx], E[idx],
                             m0[idx])
            pa = np.linalg.norm(pv, axis=1)
            out["pdg"].append(np.full(idx.size, c)); out["x"].append(x[idx]); out["t"].append(t[idx])
            out["u"].append(pv / np.maximum(pa, 1e-300)[:, None]); out["p"].append(pa); out["parent"].append(idx)

    pi = np.flatnonzero(np.abs(pdg) == 211)
    if pi.size:
        s = np.sign(pdg[pi])
        moms = _two_body_main(MASS[211], MASS[13], 0.0, pi.size, rng)
        for sign in (1, -1):
            k = pi[s == sign]
            if k.size:
                emit(k, (-13 * sign, 0), moms[s == sign])
    ka = np.flatnonzero(np.abs(pdg) == 321)
    if ka.size:
        cum = np.cumsum([br for br, _ in K_CHANNELS])
        ch = np.searchsorted(cum / cum[-1], rng.random(ka.size), side="right")
        for c, (_, codes) in enumerate(K_CHANNELS):
            for sign in (1, -1):
                k = ka[(ch == c) & (np.sign(pdg[ka]) == sign)]
                if not k.size or not codes:
                    continue
                cc = tuple(sign * a if a != 111 else 111 for a in codes)
                ms = [MASS[a] for a in cc]
                if len(cc) == 1:
                    moms = _two_body_main(MASS[321], ms[0], 0.0, k.size, rng)
                    emit(k, cc, moms)
                elif len(cc) == 2:
                    moms = _two_body_main(MASS[321], ms[0], ms[1], k.size, rng)
                    emit(k, cc, moms)
                else:
                    emit(k, cc, _three_body_main(MASS[321], ms, k.size, rng))
    empty = dict(x=np.zeros((0, 3)), u=np.zeros((0, 3)), pdg=np.zeros(0, np.int64), parent=np.zeros(0, np.int64),
                 p=np.zeros(0), t=np.zeros(0))
    return {kk: (np.concatenate(v) if v else empty[kk]) for kk, v in out.items()}


def _batch(n, seed):
    r = np.random.default_rng(seed)
    pdg = r.choice([211, -211, 321, -321, 2212, 13], n)
    c = r.uniform(-1.0, 1.0, n)
    ph = r.uniform(0.0, 2 * np.pi, n)
    s = np.sqrt(1 - c * c)
    u = np.stack([s * np.cos(ph), s * np.sin(ph), c], 1)
    return pdg, r.normal(0.0, 10.0, (n, 3)), u, r.uniform(0.0, 3000.0, n), r.uniform(0.0, 50.0, n)


def test_decay_bit_identical_to_the_frozen_main_code():
    pdg, x, u, p, t = _batch(20_000, 21)
    got = C.decay(pdg, x, u, p, t, np.random.default_rng(5))
    exp = _decay_main(pdg, x, u, p, t, np.random.default_rng(5))
    kaon_parents = np.abs(pdg[exp["parent"]]) == 321
    assert {abs(c) for c in exp["pdg"][kaon_parents]} >= {13, 211}    # kaon channels reached, three-body included
    assert (np.bincount(exp["parent"][kaon_parents], minlength=pdg.size) == 3).any()
    for k in ("pdg", "parent", "x", "t", "p", "u"):
        np.testing.assert_array_equal(got[k], exp[k], err_msg=k)
        assert got[k].dtype == exp[k].dtype, k
