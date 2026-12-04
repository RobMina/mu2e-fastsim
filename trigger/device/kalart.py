"""Read the stock track-fit inputs and outputs straight from an art file (uproot + NumPy): KalSeeds (LoopHelixFit),
the HelixSeed -> KalSeed associations, full HelixSeeds (with their ComboHits) and full ComboHitCollections.

art writes these collections memberwise in unsplit branches (big-endian). A collection is a header (bytecount 4,
collection version 0x400A 2, class version 0 2, class checksum 4, count 4), then each data member for all elements
in turn (an empty collection is the header alone). A member that is itself a vector of classes is one bytecounted block for all elements (bytecount, 0x400A,
version 0, checksum), then per element its count and its members memberwise; a vector of a basic type is one block
(bytecount, version 2) with a count and the values per element. Objects (BitMap, StrawId, StrawEnd, HitT0, GenVector
vectors, SVector / SMatrix, art::Ptr) are written whole, with their own bytecount, version 0 and checksum
(art classes: version 10, no checksum). The layouts below were read from the file's TStreamerInfo
(Offline v13_41_01); every decoder checks every header, checksum and length it reads, and that it ends exactly where
the event's blob ends.

art::ProductID values are crc32 of the product's branch name (e.g. ``mu2e::HelixSeeds_TrigHelixMergerDe__TriggerReplay.``);
`product_id` computes them, so an art::Ptr can be resolved to its collection.
"""
from __future__ import annotations

import struct
import zlib

import numpy as np

from .caloart import _blobs

KALSEEDS = "mu2e::KalSeeds_{label}__{process}.obj"
HELIXSEEDS = "mu2e::HelixSeeds_{label}__{process}.obj"
COMBOHITS = "mu2e::ComboHitCollection_{label}__{process}.obj"
TIMECLUSTERS = "mu2e::TimeClusters_{label}__{process}.obj"
ASSNS = "mu2e::HelixSeedmu2e::KalSeedvoidart::Assns_{label}__{process}.obj"

# class checksums of the streamed classes (TStreamerInfo of the replay files)
CK = {"KalSeed": 0x1EEC8A50, "KalSegment": 0x6E9247F7, "KalIntersection": 0xD54F4301, "TrkStrawHitSeed": 0xD2EB4AA1,
      "TrkStrawHitCalib": 0x75016428, "TrkStraw": 0x9BA5A738, "TrkParamHitSeed": 0xB1A84EE5,
      "TrkCaloHitSeed": 0x74E16B5A, "BitMapTrkFitFlag": 0x9E4CD9F6, "TrkFitFlagDetail": 0xE1A18958,
      "BitMapStrawHitFlag": 0xA120E142, "StrawHitFlagDetail": 0xFA1AF404, "BitMapKKSHFlag": 0xBEDCE94B,
      "KKSHFlagDetail": 0xDDCD8F19, "StrawId": 0x48F70F97, "StrawEnd": 0x56A564B7, "HitT0": 0xAB886EE5,
      "DV3F": 0x54562564, "C3F": 0xEAFBA00A, "DV3D": 0x3E40083C, "C3D": 0x85B02CE8, "DV2F": 0x137F3E11,
      "C2F": 0x195C8EA1, "PSE": 0xCD6E9F02, "PS": 0x504243ED, "SVector6": 0x40AB2293, "SMatrixSym6": 0xF92D9E9C,
      "MatRepSym6": 0x56B128CE, "ComboHit": 0x5F7E22BD, "ComboHitCollection": 0x9016D784, "StrawIdMask": 0x1DE48FC4,
      "HelixSeed": 0x78821997, "TrkT0": 0x111FCE06, "RobustHelix": 0x979EEB86, "Helicity": 0x085C9DF8,
      "HelixRecoDir": 0xA96A5A9A, "PairRefCoreKey": 0x616AB856, "BitMapStrawFlag": 0x55A95C85,
      "StrawFlagDetail": 0xA0F6D095}

# TrkFitFlag bits (RecoDataProducts/inc/TrkFitFlag.hh bit_type)
FITFLAG = {"hitsOK": 0, "circleOK": 1, "phizOK": 2, "helixOK": 3, "seedOK": 4, "kalmanOK": 5, "circleInit": 6,
           "phizInit": 7, "circleConverged": 8, "phizConverged": 9, "helixConverged": 10, "seedConverged": 11,
           "kalmanConverged": 12, "MatCorr": 13, "BFCorr": 14, "FitOK": 15, "KSF": 16, "KFF": 17, "TPRHelix": 18,
           "CPRHelix": 19, "Straight": 20, "KKLoopHelix": 21, "KKCentralHelix": 22, "KKLine": 23, "APRHelix": 24,
           "MPRHelix": 25, "AmbFitDir": 26, "Regrown": 27, "MCSeed": 31}

TSH_FLOATS1 = ("bkgqual", "signqual", "driftqual", "chi2qual", "edep")
TSH_FLOATS2 = ("wdist", "werr", "tottdrift")
TSH_FLOATS3 = ("ptoca", "stoca", "rdoca", "rdocavar", "rdt", "rtocavar", "udoca", "udocavar", "udt", "utocavar",
               "rupos", "uupos", "rdrift", "cdrift", "sderr", "uderr", "dvel", "lang",
               "utresid", "utresidmvar", "utresidpvar", "udresid", "udresidmvar", "udresidpvar",
               "ulresid", "ulresidmvar", "ulresidpvar", "rtresid", "rtresidmvar", "rtresidpvar",
               "rdresid", "rdresidmvar", "rdresidpvar", "rlresid", "rlresidmvar", "rlresidpvar",
               "ustrawdist", "ustrawphi", "uwirephi", "wdot")
TSH_FLOATS4 = ("trklen", "hitlen", "stime")
TRKSTRAW_FLOATS = ("doca", "docavar", "toca", "dirdot", "gaspath", "wallpath", "wirepath", "radlen", "dmom", "phi")
TCH_FLOATS = ("cdepth", "trkdepth", "rdoca", "rptoca", "rtocavar", "rdt", "udoca", "uptoca", "utocavar", "udt",
              "tresid", "tresidmvar", "tresidpvar")
VECTOR_VERSION = 10                 # std::vector<double> member block version
CH_FLOATS = ("uvar", "vvar", "wvar", "hcostvar", "hphivar", "wdist", "time", "timevar", "edep", "qual")
CH_FLOATS2 = ("hphi", "xyWeight", "zphiWeight", "dtime", "ptime")


def product_id(branch):
    """art::ProductID of a product, from its branch name (with or without the trailing ``.obj`` / ``.``)."""
    if branch.endswith(".obj"):
        branch = branch[:-3]
    if not branch.endswith("."):
        branch += "."
    return zlib.crc32(branch.encode())


class _Cur:
    """A big-endian cursor over one event's blob."""

    def __init__(self, data, start, stop):
        self.b, self.at, self.stop = data, start, stop

    def _arr(self, fmt, n, size):
        a = np.frombuffer(self.b, dtype=fmt, count=n, offset=self.at).astype(np.dtype(fmt).newbyteorder("="))
        self.at += n * size
        return a

    def f4(self, n=None):
        return self._arr(">f4", n, 4) if n is not None else self._one(">f", 4)

    def f8(self, n=None):
        return self._arr(">f8", n, 8) if n is not None else self._one(">d", 8)

    def i4(self, n=None):
        return self._arr(">i4", n, 4) if n is not None else self._one(">i", 4)

    def u4(self, n=None):
        return self._arr(">u4", n, 4) if n is not None else self._one(">I", 4)

    def u2(self, n=None):
        return self._arr(">u2", n, 2) if n is not None else self._one(">H", 2)

    def u8(self, n=None):
        return self._arr(">u8", n, 8) if n is not None else self._one(">Q", 8)

    def u1(self, n=None):
        if n is None:
            v = self.b[self.at]
            self.at += 1
            return v
        a = np.frombuffer(self.b, dtype=np.uint8, count=n, offset=self.at).copy()
        self.at += n
        return a

    def i1(self, n):
        a = np.frombuffer(self.b, dtype=np.int8, count=n, offset=self.at).copy()
        self.at += n
        return a

    def _one(self, fmt, size):
        v = struct.unpack_from(fmt, self.b, self.at)[0]
        self.at += size
        return v

    def bc(self):
        """A bytecount; returns the offset where its object ends."""
        v = self.u4()
        if not v & 0x40000000:
            raise ValueError(f"no bytecount at {self.at - 4}")
        return self.at + (v & 0x3FFFFFFF)

    def obj(self, ck, size=None):
        """Header of a foreign class written whole: bytecount, version 0, checksum. Returns its end."""
        end = self.bc()
        ver, c = self.u2(), self.u4()
        if ver != 0 or c != ck:
            raise ValueError(f"unexpected object header (version {ver}, checksum {c:#x}, expected {ck:#x}) at {self.at}")
        if size is not None and end - self.at != size:
            raise ValueError(f"unexpected object size {end - self.at} (expected {size})")
        return end

    def art(self):
        """Header of an art class (bytecount, version 10 or 11). Returns its end."""
        end = self.bc()
        ver = self.u2()
        if ver not in (10, 11):
            raise ValueError(f"unexpected art class version {ver}")
        return end

    def coll(self, ck):
        """Memberwise collection header; returns (end, n)."""
        end = self.bc()
        cv, ver, c = self.u2(), self.u2(), self.u4()
        if cv != 0x400A or ver != 0 or c != ck:
            raise ValueError(f"unexpected collection header ({cv:#x}, {ver}, {c:#x}, expected {ck:#x})")
        return end, self.i4()

    def member_vec(self, ck):
        """Header of a vector-of-class member block (memberwise, no count); returns its end."""
        end = self.bc()
        cv, ver, c = self.u2(), self.u2(), self.u4()
        if cv != 0x400A or ver != 0 or c != ck:
            raise ValueError(f"unexpected member vector header ({cv:#x}, {ver}, {c:#x}, expected {ck:#x})")
        return end

    def end(self, end, what):
        if self.at != end:
            raise ValueError(f"{what}: ended at {self.at}, expected {end}")

    # objects written whole, n at a time -----------------------------------------------------------------------
    def bitmaps(self, n, ck, ckd):
        """n BitMap<Detail> objects (bytecount, version, checksum, the empty base, _value uint32)."""
        out = np.empty(n, np.int64)
        for k in range(n):
            e = self.obj(ck, 14)
            if self.obj(ckd, 0) != self.at:
                raise ValueError("unexpected BitMap base")
            out[k] = self.u4()
            self.end(e, "BitMap")
        return out

    def straw_ids(self, n):
        out = np.empty(n, np.int64)
        for k in range(n):
            self.obj(CK["StrawId"], 2)
            out[k] = self.u2()
        return out

    def straw_ends(self, n):
        out = np.empty(n, np.int64)
        for k in range(n):
            self.obj(CK["StrawEnd"], 1)
            out[k] = self.i1(1)[0]
        return out

    def hit_t0s(self, n):
        out = np.empty((n, 2), np.float32)
        for k in range(n):
            self.obj(CK["HitT0"], 8)
            out[k] = self.f4(2)
        return out

    def vec3f(self, n):
        """n DisplacementVector3D<Cartesian3D<float>> (x, y, z float)."""
        out = np.empty((n, 3), np.float32)
        for k in range(n):
            e = self.obj(CK["DV3F"], 22)
            self.obj(CK["C3F"], 12)
            out[k] = self.f4(3)
            self.end(e, "DV3F")
        return out

    def vec3d(self):
        e = self.obj(CK["DV3D"], 34)
        self.obj(CK["C3D"], 24)
        v = self.f8(3)
        self.end(e, "DV3D")
        return v

    def vec2f(self, n):
        out = np.empty((n, 2), np.float32)
        for k in range(n):
            e = self.obj(CK["DV2F"], 18)
            self.obj(CK["C2F"], 8)
            out[k] = self.f4(2)
            self.end(e, "DV2F")
        return out

    def pstate(self):
        """KinKal::ParticleStateEstimate: state_ (x, y, z, px, py, pz) double, time_, mass_, charge_, and the
        symmetric 6x6 covariance (21 doubles, ROOT MatRepSym lower-triangle order)."""
        e = self.obj(CK["PSE"])
        eb = self.obj(CK["PS"])
        self.obj(CK["SVector6"], 48)
        st = self.f8(6)
        t, m, q = self.f8(), self.f8(), self.i4()
        self.end(eb, "ParticleState")
        es = self.obj(CK["SMatrixSym6"])
        self.obj(CK["MatRepSym6"], 168)
        cov = self.f8(21)
        self.end(es, "SMatrix")
        self.end(e, "ParticleStateEstimate")
        return {"state": st, "time": t, "mass": m, "charge": q, "cov": cov}

    def ptr(self):
        """art::Ptr: (ProductID value, key); key 2**64-1 for a null Ptr."""
        e = self.art()
        pid = self.refcore()
        key = self.u8()
        self.end(e, "art::Ptr")
        return pid, key

    def refcore(self):
        e = self.art()
        self.art()
        pid = self.u4()
        if self.art() != self.at:
            raise ValueError("unexpected RefCore transients")
        self.end(e, "RefCore")
        return pid


def sym6(cov21):
    """The full 6x6 matrix of a ROOT MatRepSym<double,6> (lower triangle, row by row)."""
    m = np.empty((6, 6))
    k = 0
    for i in range(6):
        for j in range(i + 1):
            m[i, j] = m[j, i] = cov21[k]
            k += 1
    return m


def _kalsegments(c, nseed):
    end = c.member_vec(CK["KalSegment"])
    out = []
    for _ in range(nseed):
        m = c.i4()
        tmin, tmax = c.f8(m), c.f8(m)
        bnom = np.stack([c.vec3d() for _ in range(m)]) if m else np.zeros((0, 3))
        ps = [c.pstate() for _ in range(m)]
        dflt = c.f8(m)
        out.append([{"tmin": float(tmin[k]), "tmax": float(tmax[k]), "bnom": bnom[k], **ps[k], "dflt": float(dflt[k])}
                    for k in range(m)])
    c.end(end, "KalSegments")
    return out


def _empty_member(c, ck, nseed, what):
    end = c.member_vec(ck)
    for _ in range(nseed):
        if c.i4() != 0:
            raise ValueError(f"{what}: non-empty (not decoded)")
    c.end(end, what)


def _trkstrawhits(c, nseed):
    end = c.member_vec(CK["TrkStrawHitSeed"])
    out = []
    for _ in range(nseed):
        m = c.i4()
        h = {"index": c.u2(m).astype(np.int64), "sid": c.straw_ids(m), "eend": c.straw_ends(m),
             "flag": c.bitmaps(m, CK["BitMapStrawHitFlag"], CK["StrawHitFlagDetail"]),
             "kkshflag": c.bitmaps(m, CK["BitMapKKSHFlag"], CK["KKSHFlagDetail"]),
             "ambig": c.i4(m).astype(np.int64), "algo": c.i4(m).astype(np.int64), "frozen": c.u1(m).astype(np.int64)}
        for k in TSH_FLOATS1:
            h[k] = c.f4(m)
        h["etime"] = c.f4(2 * m).reshape(m, 2)
        for k in TSH_FLOATS2:
            h[k] = c.f4(m)
        h["tot"] = c.f4(2 * m).reshape(m, 2)
        for k in TSH_FLOATS3:
            h[k] = c.f4(m)
        h["upoca"] = c.vec3f(m)
        h["t0"] = c.hit_t0s(m)
        for k in TSH_FLOATS4:
            h[k] = c.f4(m)
        out.append(h)
    c.end(end, "TrkStrawHitSeeds")
    return out


def _trkstraws(c, nseed):
    end = c.member_vec(CK["TrkStraw"])
    out = []
    for _ in range(nseed):
        m = c.i4()
        h = {"sid": c.straw_ids(m), "flag": c.bitmaps(m, CK["BitMapStrawFlag"], CK["StrawFlagDetail"]),
             "pcalc": c.i4(m).astype(np.int64), "poca": c.vec3f(m)}
        for k in TRKSTRAW_FLOATS:
            h[k] = c.f4(m)
        out.append(h)
    c.end(end, "TrkStraws")
    return out


def _caloseed(c):
    e = c.obj(CK["TrkCaloHitSeed"])
    pid, key = c.ptr()
    h = {"cluster_pid": pid, "cluster": -1 if key == 0xFFFFFFFFFFFFFFFF else int(key),
         "flag": int(c.bitmaps(1, CK["BitMapStrawHitFlag"], CK["StrawHitFlagDetail"])[0])}
    for k in TCH_FLOATS:
        h[k] = np.float32(c.f4())
    h["cpos"], h["tmom"] = c.vec3f(1)[0], c.vec3f(1)[0]
    for k in ("trklen", "hitlen", "time", "terr"):
        h[k] = np.float32(c.f4())
    h["t0"] = c.hit_t0s(1)[0]
    h["rerr"] = np.float32(c.f4())
    c.end(e, "TrkCaloHitSeed")
    return h


def decode_kalseeds(data, offsets):
    """Per event a list of KalSeeds: {particle, status, chisq, ndof, fitcon, maxgap, avggap, dtol, segments (list of
    {tmin, tmax, bnom, state, time, mass, charge, cov (21), dflt}), hits (TrkStrawHitSeed columns), straws
    (TrkStraw columns: the straws the fit crossed, with their material), domainbounds,
    chit (TrkCaloHitSeed), flt0}. Intersections, hit calibrations and parameter hits must be empty (the
    trigger configuration saves none)."""
    out = []
    for s, e in zip(offsets[:-1], offsets[1:]):
        c = _Cur(data, int(s), int(e))
        end, n = c.coll(CK["KalSeed"])
        if n == 0:                                   # an empty collection has no member blocks
            c.end(end, "empty KalSeeds")
            c.end(int(e), "KalSeeds blob")
            out.append([])
            continue
        seeds = [{} for _ in range(n)]
        tpart = c.i4(n)
        status = c.bitmaps(n, CK["BitMapTrkFitFlag"], CK["TrkFitFlagDetail"])
        cols = {k: c.f4(n) if k != "ndof" else c.i4(n) for k in ("chisq", "ndof", "fitcon", "maxgap", "avggap", "dtol")}
        segs = _kalsegments(c, n)
        _empty_member(c, CK["KalIntersection"], n, "KalIntersections")
        hits = _trkstrawhits(c, n)
        _empty_member(c, CK["TrkStrawHitCalib"], n, "TrkStrawHitCalibs")
        straws = _trkstraws(c, n)
        _empty_member(c, CK["TrkParamHitSeed"], n, "TrkParamHitSeeds")
        dend = c.bc()
        dv = c.u2()
        if dv != VECTOR_VERSION:
            raise ValueError(f"unexpected vector<double> version {dv}")
        dbs = []
        for _ in range(n):
            m = c.i4()
            dbs.append(c.f8(m))
        c.end(dend, "domainbounds")
        chits = [_caloseed(c) for _ in range(n)]
        flt0 = c.f4(n)
        c.end(end, "KalSeeds")
        c.end(int(e), "KalSeeds blob")
        for k in range(n):
            seeds[k] = {"particle": int(tpart[k]), "status": int(status[k]),
                        **{q: (int(v[k]) if q == "ndof" else np.float32(v[k])) for q, v in cols.items()},
                        "segments": segs[k], "hits": hits[k], "straws": straws[k], "domainbounds": dbs[k], "chit": chits[k],
                        "flt0": np.float32(flt0[k])}
        out.append(seeds)
    return out


def decode_assns(data, offsets):
    """art::Assns<HelixSeed, KalSeed> per event: list of (helix product id, helix key, kalseed product id, kalseed
    key), in stored order."""
    out = []
    for s, e in zip(offsets[:-1], offsets[1:]):
        c = _Cur(data, int(s), int(e))
        end = c.art()
        if c.art() != c.at:
            raise ValueError("unexpected AssnsBase")
        sides = []
        for _ in range(2):
            ve, n = c.coll(CK["PairRefCoreKey"])
            pids = [c.refcore() for _ in range(n)]
            keys = c.u8(n)
            c.end(ve, "Assns side")
            sides.append((pids, keys))
        c.end(end, "Assns")
        c.end(int(e), "Assns blob")
        (p1, k1), (p2, k2) = sides
        if len(p1) != len(p2):
            raise ValueError("Assns sides differ in length")
        out.append([(p1[i], int(k1[i]), p2[i], int(k2[i])) for i in range(len(p1))])
    return out


def _combohits(c):
    """The vector<ComboHit> base of a ComboHitCollection (memberwise) -> columns."""
    end, n = c.coll(CK["ComboHit"])
    h = {"pos": c.vec3f(n), "udir": c.vec2f(n), "hdir": c.vec3f(n)}
    for k in CH_FLOATS:
        h[k] = c.f4(n)
    h["flag"] = c.bitmaps(n, CK["BitMapStrawHitFlag"], CK["StrawHitFlagDetail"])
    h["sid"] = c.straw_ids(n)
    lev, msk = np.empty(n, np.int64), np.empty(n, np.int64)
    for k in range(n):
        c.obj(CK["StrawIdMask"], 6)
        lev[k], msk[k] = c.i4(), c.u2()
    h["mask_level"], h["mask"] = lev, msk
    h["eend"] = c.straw_ends(n)
    h["tot"] = c.f4(2 * n).reshape(n, 2)
    h["etime"] = c.f4(2 * n).reshape(n, 2)
    h["ncombo"] = c.u2(n).astype(np.int64)
    h["nsh"] = c.u2(n).astype(np.int64)
    h["pind"] = c.u2(8 * n).reshape(n, 8).astype(np.int64)
    for k in CH_FLOATS2:
        h[k] = c.f4(n)
    c.end(end, "ComboHits")
    return h


def _combohit_collection(c):
    end = c.obj(CK["ComboHitCollection"])
    h = _combohits(c)
    pe = c.art()
    h["parent"] = c.refcore()
    c.end(pe, "ProductPtr")
    h["sort"] = c.i4()
    c.end(end, "ComboHitCollection")
    return h


def decode_combo_hits(data, offsets):
    """Per event a ComboHitCollection: columns pos [n, 3], udir [n, 2], hdir [n, 3], uvar ... qual, flag, sid,
    mask_level, mask, eend, tot [n, 2], etime [n, 2], ncombo, nsh, pind [n, 8], hphi, xyWeight, zphiWeight, dtime,
    ptime; parent (the parent collection's ProductID, 0 for none) and sort."""
    out = []
    for s, e in zip(offsets[:-1], offsets[1:]):
        c = _Cur(data, int(s), int(e))
        out.append(_combohit_collection(c))
        c.end(int(e), "ComboHitCollection blob")
    return out


def decode_helix_seeds_full(data, offsets):
    """Per event a list of HelixSeeds: t0, t0err (TrkT0 doubles), hits (a ComboHitCollection, as decode_combo_hits),
    rcent, fcent, radius, lambda, fz0, chi2xy, chi2zphi (float), helicity, status, slope, slopeErr, chi2ndof
    (HelixRecoDir), propdir, tc (time cluster: ProductID, key; key -1 for null), edepavg."""
    out = []
    for s, e in zip(offsets[:-1], offsets[1:]):
        c = _Cur(data, int(s), int(e))
        end, n = c.coll(CK["HelixSeed"])
        if n == 0:
            c.end(end, "empty HelixSeeds")
            c.end(int(e), "HelixSeeds blob")
            out.append([])
            continue
        seeds = [{} for _ in range(n)]
        for k in range(n):
            c.obj(CK["TrkT0"], 16)
            seeds[k]["t0"], seeds[k]["t0err"] = c.f8(), c.f8()
        for k in range(n):
            seeds[k]["hits"] = _combohit_collection(c)
        for k in range(n):
            he = c.obj(CK["RobustHelix"])
            for name in ("rcent", "fcent", "radius", "lambda", "fz0", "chi2xy", "chi2zphi"):
                seeds[k][name] = np.float32(c.f4())
            c.obj(CK["Helicity"], 4)
            seeds[k]["helicity"] = c.i4()
            c.end(he, "RobustHelix")
        st = c.bitmaps(n, CK["BitMapTrkFitFlag"], CK["TrkFitFlagDetail"])
        for k in range(n):
            seeds[k]["status"] = int(st[k])
            c.obj(CK["HelixRecoDir"], 12)
            seeds[k]["slope"], seeds[k]["slopeErr"], seeds[k]["chi2ndof"] = (np.float32(x) for x in c.f4(3))
        pd = c.i4(n)
        for k in range(n):
            seeds[k]["propdir"] = int(pd[k])
            pid, key = c.ptr()
            seeds[k]["tc"] = (pid, -1 if key == 0xFFFFFFFFFFFFFFFF else int(key))
        ed = c.f4(n)
        for k in range(n):
            seeds[k]["edepavg"] = np.float32(ed[k])
        c.end(end, "HelixSeeds")
        c.end(int(e), "HelixSeeds blob")
        out.append(seeds)
    return out


def present(tree, branch):
    """The art Wrapper's `present` flag per entry of a product branch (``....obj`` or the product name): False where
    the producer did not run in that event (e.g. a trigger path stopped before it); the stored collection is then
    empty and says nothing about the module's result."""
    name = branch[:-4] if branch.endswith(".obj") else branch.rstrip(".")
    return np.asarray(tree[f"{name}./{name}.present"].array(library="np"), bool)


def read(path, labels, process="TriggerReplay"):
    """{label: per-event KalSeed lists} and {label: per-event Assns lists} of the LoopHelixFit instances `labels`."""
    import uproot
    with uproot.open(path) as f:
        t = f["Events"]
        ks = {lab: decode_kalseeds(*_blobs(t[KALSEEDS.format(label=lab, process=process)])) for lab in labels}
        an = {lab: decode_assns(*_blobs(t[ASSNS.format(label=lab, process=process)])) for lab in labels}
    return ks, an
