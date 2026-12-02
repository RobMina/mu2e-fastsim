"""layout.offline_counters_text: Offline's bar formula (geometry.from_offline_config, CosmicRayShieldMaker with the
prism keys) on the written text must give exactly the bars layout.build scores, for rectangles, open and interlocked
prisms, a closed-up sector chain, shifts and fillers. Synthetic counters only."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from crvfastsim import geometry as G                                     # noqa: E402
from crvfastsim.design import layout as L                                # noqa: E402
from crvfastsim.design import module as M                                # noqa: E402
from test_design import COUNTERS                                         # noqa: E402

# A2 follows A along their common gap direction (stock extent of A: 3 x (16 x 51.34 + 7 x 0.2 + 3.66) = 2479.5 mm),
# so the layout closes it up; B stands alone
CHAIN = COUNTERS.replace('{"A", "B"}', '{"A", "A2", "B"}') + """
vector<double> crs.layerDirectionA2 = {0, 1, 0};
vector<double> crs.gapDirectionA2 = {0, 0, 1};
vector<double> crs.offsetDirectionA2 = {0, 0, -1};
double crs.scintillatorBarLengthA2 = 3000;
int crs.nModulesA2 = 2;
int crs.nCountersPerModuleA2 = 16;
vector<double> crs.firstCounterA2 = {0, 3000, 2479.5};
string crs.name = "test";
double crs.fiberSeparation = 26.0;
"""

RECT = M.Design(n_layers=6, thickness=30.0, width=42.38, absorber=9.79)
TRI = M.Design(n_layers=6, thickness=30.0, width=42.38, absorber=9.79, profile="triangle")
TRI_LOCK = M.Design(n_layers=6, thickness=30.0, width=42.38, absorber=9.79, profile="triangle", interlock=True)
PLACE = L.Placement(shifts={"A": 12.5, "B": -4.0}, moves={"B": [0.0, 0.0, 7.0]})


@pytest.fixture
def chain(tmp_path):
    p = tmp_path / "crv_counters_chain.txt"
    p.write_text(CHAIN)
    return str(p)


def _offline(text, tmp_path, tag):
    p = tmp_path / f"offline_{tag}.txt"
    p.write_text(text)
    return G.from_offline_config(str(p))


def _assert_same_bars(og, dg):
    assert og.nbars == dg.nbars
    for k in ("sector", "module", "layer"):
        assert np.array_equal(getattr(og, k), getattr(dg, k)), k
    ncnt = np.array([(int(dg.counter[dg.sector == s].max()) + 1) // (int(dg.module[dg.sector == s].max()) + 1)
                     for s in range(len(dg.sector_names))])
    assert np.array_equal(og.module * ncnt[og.sector] + og.counter, dg.counter)
    assert np.allclose(og.center, dg.center, rtol=0, atol=1e-6)
    hl = np.take_along_axis(og.halflen, og.local_to_world, axis=1)       # Mu2e -> local (thickness, width, length)
    assert np.allclose(hl, dg.halflen, rtol=0, atol=1e-9)
    if dg.orient is None:
        assert og.orient is None
    else:
        assert np.array_equal(og.orient, dg.orient)


@pytest.mark.parametrize("design", [RECT, TRI, TRI_LOCK], ids=["rect", "tri", "tri_lock"])
def test_offline_bars_are_the_scored_bars(chain, tmp_path, design):
    off = L.offline_counters_text(design, PLACE, chain, name="g1x_test", fiber_from_base=12.75
                                  if design.profile == "triangle" else None)
    dg = L.build(design, L.counters_text(design, PLACE, chain))
    og = _offline(off, tmp_path, design.profile)
    assert og.sector_names == [n[:-1] + L.OFFLINE_FILLER if n.endswith(L.FILLER) else n for n in dg.sector_names]
    assert len(dg.sector_names) > 3                                      # fillers present
    _assert_same_bars(og, dg)
    c = G.parse_simpleconfig(off)
    assert c["crs.name"] == "g1x_test" and int(c["crs.nLayers"]) == 6
    assert c["crs.gapBetweenLayers"] == [9.79] * 5
    if design.profile == "triangle":
        assert c["crs.counterProfile"] == "prism" and c["crs.prismInterlock"] == design.interlock
        assert c["crs.prismFiberFromBase"] == 12.75
    else:
        assert "crs.counterProfile" not in c
        assert c["crs.fiberSeparation"] == pytest.approx(26.0 / 51.34 * 42.38, abs=1e-3)


def test_interlocked_chain_continues_the_pattern(chain, tmp_path):
    og = _offline(L.offline_counters_text(TRI_LOCK, None, chain), tmp_path, "lock")
    shift = 3.66 * np.hypot(42.38 / 2, 30.0) / 30.0
    for il in range(6):                       # A, its filler and A2 along +z in layer il: w/2 or w/2 + gap step only
        sel = np.isin(og.sector, [og.sector_names.index(n) for n in og.sector_names if n.startswith("A")])
        sel &= og.layer == il
        z = np.sort(og.center[sel, 2])
        dz = np.diff(z)
        assert np.all(np.isclose(dz, 42.38 / 2) | np.isclose(dz, 42.38 / 2 + shift)), il
        o = og.orient[sel][np.argsort(og.center[sel, 2])]
        assert np.all(o[1:] == -o[:-1])          # the apex alternates across module and sector boundaries


def test_stock_design_is_stock(chain, tmp_path):
    og = _offline(L.offline_counters_text(M.Design(), None, chain), tmp_path, "stock")
    ref = G.from_offline_config(chain)
    assert og.sector_names == ref.sector_names and np.array_equal(og.center, ref.center)
    assert og.orient is None


def test_refuses_what_offline_cannot_build(chain):
    with pytest.raises(ValueError, match="tilted"):
        L.offline_counters_text(M.Design(tilt_deg=2.0), None, chain)
    d = M.Design(max_length=1000.0)
    with pytest.raises(NotImplementedError, match="split"):
        L.offline_counters_text(d, None, chain, L.LayoutConfig(split=True))
    with pytest.raises(ValueError, match="fiber_from_base"):
        L.offline_counters_text(TRI, None, chain, fiber_from_base=31.0)


def test_from_offline_config_prism_rules(tmp_path):
    base = COUNTERS + 'string crs.counterProfile = "prism";\n'
    for lock, pitch in ((False, 17 * 42.38 / 2 + 3.66), (True, 16 * 42.38 / 2 + 3.66 * np.hypot(21.19, 30.0) / 30.0)):
        text = base.replace("19.80", "30.0").replace("51.34", "42.38") + f"bool crs.prismInterlock = {str(lock).lower()};\n"
        og = _offline(text, tmp_path, str(lock))
        a = (og.sector == 0) & (og.layer == 0) & (og.counter == 0)
        z = og.center[a, 2]
        assert np.allclose(np.diff(z), pitch)
        assert set(og.orient[(og.sector == 0) & (og.counter % 2 == 0)]) == {1}
    odd = base.replace("nCountersPerModuleA = 16", "nCountersPerModuleA = 15") + "bool crs.prismInterlock = true;\n"
    with pytest.raises(ValueError, match="even"):
        _offline(odd, tmp_path, "odd")
