"""Fetch single files from a CVMFS repository over HTTP from a Stratum-1, without a CVMFS mount (e.g. Polaris compute
nodes, which reach the Stratum-1s through the site proxy but cannot mount CVMFS).

A thin Mu2e wrapper over the experiment-neutral ``hependpoints.cvmfs`` (catalog walk, retries with backoff, fallback
to the other Stratum-1s, SHA-1 checks of the downloaded objects, atomic writes). Mu2e keeps its import path, its command
line and its User-Agent; the servers are the library's defaults (the three public OSG Stratum-1s, which serve
mu2e.opensciencegrid.org), or $HEPEP_CVMFS_SERVERS when a site sets it.

    python3 -m mu2efastsim.cvmfsget mu2e.opensciencegrid.org /DataFiles/CRVConditions/v6_0/photonMap.root OUT
"""
import argparse
import sys

from hependpoints import cvmfs

SERVERS = cvmfs.DEFAULT_SERVERS
ATTEMPTS, BACKOFF_S, TIMEOUT_S = cvmfs.ATTEMPTS, cvmfs.BACKOFF_S, cvmfs.TIMEOUT_S
USER_AGENT = "mu2efastsim-cvmfsget"


def _get(url, **kw):
    """hependpoints.cvmfs.get with the Mu2e User-Agent: retries timeouts, network errors and HTTP 5xx (a 4xx is
    final). UVA job 21890829 lost its table fetch to one Stratum-1 timeout (2026-10-23)."""
    kw.setdefault("user_agent", USER_AGENT)
    return cvmfs.get(url, **kw)


class Repo(cvmfs.Repo):
    """One repository on the first Stratum-1 that answers (hependpoints.cvmfs.Repo with the Mu2e User-Agent)."""

    def __init__(self, repo, servers=None, http_get=None):
        super().__init__(repo, servers, http_get or _get)


def main(argv=None):
    p = argparse.ArgumentParser(prog="python3 -m mu2efastsim.cvmfsget", description=__doc__.split("\n")[0])
    p.add_argument("--server", action="append", help="Stratum-1 base URL (repeatable; default $HEPEP_CVMFS_SERVERS, "
                                                     "else the public OSG Stratum-1s)")
    p.add_argument("repository", help="repository name, e.g. mu2e.opensciencegrid.org")
    p.add_argument("path", help="absolute path inside the repository")
    p.add_argument("out", help="output file")
    a = p.parse_args(argv)
    with Repo(a.repository, a.server) as r:
        print(r.fetch(a.path, a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
