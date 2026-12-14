"""mu2efastsim.cvmfsget, the Mu2e wrapper over hependpoints.cvmfs: the Mu2e servers, User-Agent and command line, and
through the wrapper the retries (timeouts and 5xx retried with backoff, 4xx final), the fallback of data objects to
the other servers, and one file read from a catalog."""
import hashlib
import io
import sqlite3
import struct
import urllib.error
import urllib.request
import zlib

import pytest
from hependpoints import cvmfs

from mu2efastsim import cvmfsget as C

MU2E_SERVERS = ("http://cvmfs-s1fnal.opensciencegrid.org:8000", "http://cvmfs-s1bnl.opensciencegrid.org:8000",
                "http://oasis-replica.opensciencegrid.org:8000")


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _opener(script):
    calls = []

    def op(url):
        calls.append(url)
        r = script.pop(0)
        if isinstance(r, Exception):
            raise r
        return _Resp(r)
    return op, calls


def test_mu2e_servers_are_the_library_defaults(monkeypatch):
    monkeypatch.delenv(cvmfs.SERVERS_VAR, raising=False)
    assert C.SERVERS == MU2E_SERVERS == cvmfs.server_list()
    assert (C.ATTEMPTS, C.BACKOFF_S, C.TIMEOUT_S) == (4, 5.0, 60)


def test_get_sends_the_mu2e_user_agent(monkeypatch):
    seen = []

    def urlopen(req, timeout):
        seen.append((req.get_header("User-agent"), timeout))
        return _Resp(b"ok")
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    assert C._get("http://x/y") == b"ok"
    assert seen == [("mu2efastsim-cvmfsget", C.TIMEOUT_S)]


def test_retry_then_success():
    op, calls = _opener([TimeoutError("timed out"), urllib.error.URLError("reset"), b"ok"])
    slept = []
    assert C._get("u", opener=op, sleep=slept.append) == b"ok"
    assert len(calls) == 3 and slept == [C.BACKOFF_S, 2 * C.BACKOFF_S]


def test_gives_up_after_attempts():
    op, calls = _opener([TimeoutError("t")] * C.ATTEMPTS)
    with pytest.raises(TimeoutError):
        C._get("u", opener=op, sleep=lambda s: None)
    assert len(calls) == C.ATTEMPTS


def test_404_is_final():
    op, calls = _opener([urllib.error.HTTPError("u", 404, "nf", {}, None), b"never"])
    with pytest.raises(urllib.error.HTTPError):
        C._get("u", opener=op, sleep=lambda s: None)
    assert len(calls) == 1


def _fake_repo(files, tmp):
    """URL -> bytes of a one-catalog repository holding `files` {path: content} on the server http://b."""
    db = sqlite3.connect(tmp / "catalog.sqlite")
    db.execute("CREATE TABLE nested_catalogs (path TEXT, sha1 TEXT)")
    db.execute("CREATE TABLE catalog (md5path_1 INTEGER, md5path_2 INTEGER, hash BLOB, size INTEGER, flags INTEGER)")
    db.execute("CREATE TABLE chunks (md5path_1 INTEGER, md5path_2 INTEGER, offset INTEGER, hash BLOB)")
    objects = {}
    for path, content in files.items():
        raw = zlib.compress(content)
        h = hashlib.sha1(raw).digest()
        objects[h.hex()] = raw
        p1, p2 = struct.unpack("<qq", hashlib.md5(path.encode()).digest())
        db.execute("INSERT INTO catalog VALUES (?, ?, ?, ?, 0)", (p1, p2, h, len(content)))
    db.commit()
    db.close()
    cat = zlib.compress((tmp / "catalog.sqlite").read_bytes())
    root = hashlib.sha1(cat).hexdigest()
    urls = {"http://b/cvmfs/x.org/.cvmfspublished": f"C{root}\nRx.org\n".encode(),
            f"http://b/cvmfs/x.org/data/{root[:2]}/{root[2:]}C": cat}
    urls.update({f"http://b/cvmfs/x.org/data/{h[:2]}/{h[2:]}": raw for h, raw in objects.items()})
    return urls


def test_repo_reads_through_the_first_server_that_answers(tmp_path):
    urls = _fake_repo({"/DataFiles/t.txt": b"table"}, tmp_path)
    seen = []

    def http_get(url):
        seen.append(url)
        if url.startswith("http://a"):
            raise TimeoutError("a down")
        return urls[url]
    with C.Repo("x.org", servers=("http://a", "http://b"), http_get=http_get) as r:
        assert isinstance(r, cvmfs.Repo) and r.server == "http://b"
        out = r.fetch("/DataFiles/t.txt", str(tmp_path / "sub" / "t.txt"))
        with pytest.raises(FileNotFoundError):
            r.read("/DataFiles/missing.txt")
    assert open(out, "rb").read() == b"table" and seen[0].startswith("http://a")


def test_repo_defaults_to_the_mu2e_servers_and_user_agent(monkeypatch):
    monkeypatch.delenv(cvmfs.SERVERS_VAR, raising=False)
    seen = []

    def get(url, **kw):
        seen.append((url, kw.get("user_agent")))
        return b"C" + b"0" * 40 + b"\n"
    monkeypatch.setattr(cvmfs, "get", get)
    r = C.Repo("mu2e.opensciencegrid.org")
    assert r.servers == MU2E_SERVERS and r.server == MU2E_SERVERS[0]
    assert seen == [(f"{MU2E_SERVERS[0]}/cvmfs/mu2e.opensciencegrid.org/.cvmfspublished", "mu2efastsim-cvmfsget")]


def test_object_falls_back_to_next_server():
    seen = []

    def fake_get(url, **kw):
        seen.append(url)
        if url.startswith("http://a"):
            raise TimeoutError("a down")
        return zlib.compress(b"payload")
    r = C.Repo.__new__(C.Repo)
    r.repo, r.servers, r.server, r._cat, r._get = "x.org", ("http://a", "http://b"), "http://a", {}, fake_get
    assert r._object("abcdef") == b"payload"
    assert seen[0].startswith("http://a") and seen[1].startswith("http://b")


def test_command_line_keeps_repo_path_out(monkeypatch, tmp_path, capsys):
    made = []

    class FakeRepo:
        def __init__(self, repo, servers=None):
            made.append((repo, servers))

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def fetch(self, path, out):
            made.append((path, out))
            return out
    monkeypatch.setattr(C, "Repo", FakeRepo)
    out = str(tmp_path / "photonMap.root")
    assert C.main(["mu2e.opensciencegrid.org", "/DataFiles/CRVConditions/v6_0/photonMap.root", out]) == 0
    assert made == [("mu2e.opensciencegrid.org", None), ("/DataFiles/CRVConditions/v6_0/photonMap.root", out)]
    assert capsys.readouterr().out.strip() == out
