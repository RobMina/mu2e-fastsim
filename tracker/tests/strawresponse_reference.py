"""Scalar transcription of the StrawResponse pieces the straw-hit reconstruction calls, Offline v13_52_00 (SimJob
MDC2025bj), for the port tests: StrawResponseMaker (the energy grid and the per-straw mean half propagation velocity),
StrawResponse::PieceLine, halfPropV, wpRes, TOTdriftTime and TOTdriftTimeError (TrackerConditions/src/StrawResponse*.cc).

Python floats are C++ doubles; one statement per C++ statement, in its order. A float argument (the ComboHit energy,
the TOT) is passed as the value the C++ call promotes. static_cast<size_t> of a negative quotient of -1 or below wraps
to a huge size_t (the last bin after min), as the port assumes (trkfastsim.reco.hitreco._size_t_bin).
"""
import math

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
