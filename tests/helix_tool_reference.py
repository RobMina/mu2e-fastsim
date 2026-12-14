"""A literal transcription of HelixTool::hitRatio and HelixTool::liveFraction (Mu2e Offline v13_52_00 (SimJob
MDC2025bj), Mu2eUtilities/src/HelixTool.cc, Mu2e/Offline#2035) for the device port's tests: the faces a helix crosses
inside the tracker envelope, each counted with the fraction of live straws at the crossing (StrawNoSignal: TrackerStatus
noSignal || suppress). numpy float32 scalars for every C++ float, float64 where stock computes in double (the
Hep3Vector straw midpoints and directions, the `1.` of the ternary)."""
import numpy as np

f = np.float32
D = np.float64
NPANELS, NSTRAWS, NFACES = 6, 96, 2


def live_fraction(geo, live, plane, face, X, Y):
    """HelixTool::liveFraction. geo: midx, midy, dirx, diry, hlen [216, 96] (double, unique panel order); live
    [216, 96] bool; X, Y float32 crossing."""
    X, Y = f(X), f(Y)
    best, brho, nx, ny = None, f(0), f(0), f(0)
    for ipn in range(face, NPANELS, NFACES):
        up = plane * NPANELS + ipn
        mx, my, dx, dy = D(geo["midx"][up, 0]), D(geo["midy"][up, 0]), D(geo["dirx"][up, 0]), D(geo["diry"][up, 0])
        along = f(mx * dx + my * dy)
        px = f(mx - D(along) * dx)
        py = f(my - D(along) * dy)
        norm = f(np.sqrt(px * px + py * py))
        if norm <= 0.:
            continue
        px = px / norm
        py = py / norm
        rho = X * px + Y * py
        if best is None or rho > brho:
            best, brho, nx, ny = up, rho, px, py
    if best is None:
        return f(1)

    def straw_rho(s):
        return f(D(geo["midx"][best, s]) * D(nx) + D(geo["midy"][best, s]) * D(ny))

    rho0, rhomax = straw_rho(0), straw_rho(NSTRAWS - 1)
    if brho < rho0 or brho > rhomax:
        return f(1)
    if rhomax > rho0:
        v = (brho - rho0) / (rhomax - rho0) * f(NSTRAWS - 1)
        t = np.trunc(v)
        sest = int(t + np.sign(v)) if abs(v - t) >= 0.5 else int(t)     # std::lround
    else:
        sest = 0
    sest = min(max(sest, 0), NSTRAWS - 1)
    mx, my = D(geo["midx"][best, sest]), D(geo["midy"][best, sest])
    if abs((D(X) - mx) * D(geo["dirx"][best, sest]) + (D(Y) - my) * D(geo["diry"][best, sest])) > \
            D(geo["hlen"][best, sest]):
        return f(1)
    nlive = f(0)
    for layer in range(2):
        nearest, dmin = -1, f(0)
        for s in range(max(0, sest - 2), min(NSTRAWS - 1, sest + 2) + 1):
            if s % 2 != layer:                                           # StrawId::layer(): straw & 1
                continue
            d = abs(straw_rho(s) - brho)
            if nearest < 0 or d < dmin:
                nearest, dmin = s, d
        if nearest >= 0 and live[best, nearest]:
            nlive = nlive + f(1)
    return nlive / f(2)


def hit_ratio(nsh, crossings, geo=None, live=None):
    """HelixTool::hitRatio: crossings, per (plane, face) in loop order, (X, Y, inside) with X, Y float32; geo / live
    None: no StrawNoSignal (each crossing adds 1)."""
    e = f(1e-6)
    for k, (X, Y, inside) in enumerate(crossings):
        if not inside:
            continue
        w = D(live_fraction(geo, live, k // 2, k % 2, X, Y)) if live is not None else D(1.)
        e = f(D(e) + w)
    return f(nsh) / e
