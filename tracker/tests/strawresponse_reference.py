"""Scalar transcription of the StrawResponse pieces the straw-hit reconstruction calls, Offline v13_52_00 (SimJob
MDC2025bj), for the port tests: StrawResponseMaker (the energy grid and the per-straw mean half propagation velocity),
StrawResponse::PieceLine, halfPropV, wpRes, wireDistance, TOTdriftTime and TOTdriftTimeError
(TrackerConditions/src/StrawResponse*.cc), and the arithmetic of StrawHitRecoUtils::createComboHit after the energy
(`combo_hit`: TDCTimes, the bunch-time subtraction, position, Rho, the corrected time).

Python floats are C++ doubles and numpy float32 scalars C++ floats; one statement per C++ statement, in its order. A
float argument (the ComboHit energy, the TOT) is passed as the value the C++ call promotes. static_cast<size_t> of a negative quotient of -1 or below wraps
to a huge size_t (the last bin after min), as the port assumes (trkfastsim.reco.hitreco._size_t_bin).
"""
import math

import numpy as np

NSTRAWS, NUSTRAWS = 96, 36 * 6 * 96          # StrawId::_nstraws, _nustraws


def unique_straw(sid):
    """StrawId::uniqueStraw of the StrawId bits (plane << 10 | panel << 7 | straw)."""
    return ((sid >> 10) * 6 + ((sid >> 7) & 7)) * NSTRAWS + (sid & 0x7F)


class StrawResponse:
    """StrawResponseMaker + the StrawResponse members the hit reco reads, from a strawResponse configuration."""

    def __init__(self, cfg):
        # StrawResponseMaker::fromFcl
        self.edep = []
        i = 0
        while i < float(cfg["eBins"]):                    # for (int i=0;i<_config.eBins();i++), eBins a double
            self.edep.append(float(cfg["eBinWidth"]) * i)
            i += 1
        for k in ("eHalfPVScale", "tdCentralRes", "tdResSlope"):
            if len(cfg[k]) != float(cfg["eBins"]):
                raise ValueError("StrawResponse calibration vector lengths incorrect")
        if len(cfg["totDriftTime"]) != int(cfg["totTBins"]) * int(cfg["totEBins"]):
            raise ValueError("StrawResponse calibration vector lengths incorrect")
        v = [float(x) for x in cfg["strawHalfPropVelocity"]]
        if len(v) == 0:
            self.strawHalfvp = [float(cfg["defaultHalfPropVelocity"])] * NUSTRAWS
        elif len(v) % NSTRAWS == 0:
            self.strawHalfvp = [v[i % len(v)] for i in range(NUSTRAWS)]
        elif len(v) == NUSTRAWS:
            self.strawHalfvp = list(v)
        else:
            raise ValueError("StrawResponse calibration vector lengths incorrect")
        self.halfvpscale = [float(x) for x in cfg["eHalfPVScale"]]
        self.central = float(cfg["centralWirePos"])
        self.centres = [float(x) for x in cfg["tdCentralRes"]]
        self.resslope = [float(x) for x in cfg["tdResSlope"]]
        self.rmsLongErrors = bool(cfg["rmsLongErrors"])
        self.totTBins, self.totEBins = int(cfg["totTBins"]), int(cfg["totEBins"])
        self.totTBinWidth, self.totEBinWidth = float(cfg["totTBinWidth"]), float(cfg["totEBinWidth"])
        self.totdtime = [float(x) for x in cfg["totDriftTime"]]
        self.totderror = [float(x) for x in cfg["totDriftError"]]
        self.truncateLongitudinal = bool(cfg["truncateLongitudinal"])
        self.wbuf, self.slfac = float(cfg["wireLengthBuffer"]), float(cfg["strawLengthFactor"])
        self.errfac = float(cfg["errorFactor"])

    @staticmethod
    def PieceLine(xvals, yvals, xval):
        imax = int(len(xvals) - 2)
        xbin = (xvals[-1] - xvals[0]) / (len(xvals) - 1)
        ibin = min(imax, max(0, int(math.floor((xval - xvals[0]) / xbin))))
        yval = yvals[ibin]
        jbin = ibin + 1
        slope = (yvals[jbin] - yvals[ibin]) / xbin
        yval += (xval - xvals[ibin]) * slope
        return yval

    def halfPropV(self, sid, kedep):
        mean_prop_v = self.strawHalfvp[unique_straw(sid)]
        return self.PieceLine(self.edep, self.halfvpscale, kedep) * mean_prop_v

    def wpRes(self, kedep, wlen):
        tdres = self.PieceLine(self.edep, self.centres, kedep)
        if self.rmsLongErrors:
            if wlen > self.central:
                wslope = self.PieceLine(self.edep, self.resslope, kedep)
                tdres += (wlen - self.central) * wslope
        else:
            wslope = self.PieceLine(self.edep, self.resslope, kedep)
            tdres += wslope * wlen * wlen
        return max(30.0, tdres)

    def wireDistance(self, sid, slen, edep, dt):
        """-> (in range, wdist, wderr, halfpv)."""
        retval = True
        kedep = 1000.0 * edep
        halfpv = self.halfPropV(sid, kedep)
        wdist = halfpv * dt
        wderr = self.wpRes(kedep, math.fabs(wdist))
        if math.fabs(wdist) > slen + self.wbuf * wderr and self.truncateLongitudinal:
            wdist = math.copysign(slen * self.slfac, wdist)
            wderr *= self.errfac
            retval = False
        return retval, wdist, wderr, halfpv

    @staticmethod
    def _bin(q, nbins):
        """min(nbins - 1, static_cast<size_t>(q))."""
        if q <= -1.0:
            return nbins - 1
        return min(nbins - 1, int(q))                     # int() truncates toward zero

    def _index(self, tot, edep):
        totbin = self._bin(tot / self.totTBinWidth, self.totTBins)
        ebin = self._bin(edep / self.totEBinWidth, self.totEBins)
        return totbin * self.totEBins + ebin

    def TOTdriftTime(self, tot, edep):
        return self.totdtime[self._index(tot, edep)] - 0.1  # temporary kludge

    def TOTdriftTimeError(self, tot, edep):
        return self.totderror[self._index(tot, edep)]


F = np.float32
CAL, HV = 0, 1                                        # StrawEnd::cal, StrawEnd::hv


def calibrateTimes(tdc, tdcLSB, electronicsTimeDelay, panel, straw):
    """StrawResponse::calibrateTimes for one end: tdc * tdcLSB - _electronicsTimeDelay + _timeOffsetPanel[uniquePanel]
    + _timeOffsetStraw{HV,Cal}[uniqueStraw], left to right in double (a uint32 count times the double LSB), stored in
    the float TDCTimes."""
    return F(tdc * tdcLSB - electronicsTimeDelay + panel + straw)


def combo_hit(srep, sid, straw, tdc, tot, energy, pbtOffset, tdcLSB, totLSB, cuts=None):
    """StrawHitRecoUtils::createComboHit from calibrateTimes on, for one digi, in the stock types. straw: midx/y/z,
    dirx/y/z, hlen, delay (electronicsTimeDelay), panel (its panel's time offset), straw_cal / straw_hv (its own time
    offsets); tdc, tot: (cal, hv) counts; energy: the float ComboHit energy; cuts (optional): minT, maxT, minE, maxE,
    minR, maxR, which StrawHitRecoUtils holds as float members, for the selection bits."""
    times = [calibrateTimes(tdc[CAL], tdcLSB, straw["delay"], straw["panel"], straw["straw_cal"]),
             calibrateTimes(tdc[HV], tdcLSB, straw["delay"], straw["panel"], straw["straw_hv"])]
    for iend in (CAL, HV):
        times[iend] = F(float(times[iend]) - pbtOffset)               # float -= double
    eend = HV if times[HV] < times[CAL] else CAL
    tots = [F(tot[CAL] * totLSB), F(tot[HV] * totLSB)]
    selected_tot = tots[eend]
    dt = float(times[HV] - times[CAL])                                # float - float, then double
    td, dw, dwerr, halfpv = srep.wireDistance(sid, straw["hlen"], float(energy), dt)
    endSign = 2.0 * (float(eend) - 0.5)
    propd = F(straw["hlen"] + endSign * dw)
    ptime = F(float(propd) / (2 * halfpv))
    pos = [F(straw["mid" + a] + dw * straw["dir" + a]) for a in "xyz"]   # Hep3Vector sum in double, then XYZVectorF
    rho = np.sqrt(F(pos[0] * pos[0]) + F(pos[1] * pos[1]))           # XYZVectorF::Rho in float
    dtime = srep.TOTdriftTime(float(selected_tot), float(energy))
    tres = srep.TOTdriftTimeError(float(selected_tot), float(energy))
    time = float(times[eend] - ptime) - dtime                         # (float - float) - double
    out = {"et0": times[CAL], "et1": times[HV], "eend": eend, "tot0": tots[CAL], "tot1": tots[HV], "tdiv": td,
           "ptime": ptime, "x": pos[0], "y": pos[1], "z": pos[2], "rho": F(rho), "dtime": F(dtime), "time": F(time),
           "time_d": time, "wdist": F(dw), "uvar": F(dwerr * dwerr), "timevar": F(tres * tres)}
    if cuts is not None:
        c = {k: F(v) for k, v in cuts.items()}
        e = F(energy)
        out["energysel"] = bool(not (e > c["maxE"] or e < c["minE"]))
        out["radsel"] = bool(not (out["rho"] < c["minR"] or out["rho"] > c["maxR"]))
        out["timesel"] = bool(not (time < float(c["minT"]) or time > float(c["maxT"])))   # double time, float cut
    return out
