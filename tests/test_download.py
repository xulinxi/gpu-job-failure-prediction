"""Tests for download_data.py. Nothing is downloaded: the network call is replaced."""

import hashlib
import http.client
import io
import tarfile
import urllib.error
import urllib.request

import pytest

import download_data

CSV = b"job-1,user-a,Terminated\njob-2,user-b,Failed\n"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_archive(member_name: str) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        info = tarfile.TarInfo(member_name)
        info.size = len(CSV)
        tar.addfile(info, io.BytesIO(CSV))
    return buffer.getvalue()


@pytest.fixture
def tiny_table(monkeypatch):
    """A one-table "trace" whose archive stores the file under a directory name, as the real one may."""
    archive = make_archive("some/folder/tiny.csv")
    monkeypatch.setattr(download_data, "TABLES", {"tiny": (sha(archive), sha(CSV))})
    return archive


def test_table_is_extracted_into_the_data_folder_and_verified(tmp_path, monkeypatch, tiny_table):
    monkeypatch.setattr(download_data, "_download_archive",
                        lambda name, archive, archive_hash: archive.write_bytes(tiny_table))
    path = download_data.ensure_table("tiny", tmp_path / "raw")
    assert path == tmp_path / "raw" / "tiny.csv" and path.read_bytes() == CSV
    assert sorted(p.name for p in (tmp_path / "raw").iterdir()) == ["tiny.csv"]   # no folder, no archive left

    def must_not_download(*args):
        raise AssertionError("a verified file must not be downloaded again")

    monkeypatch.setattr(download_data, "_download_archive", must_not_download)
    assert download_data.ensure_table("tiny", tmp_path / "raw") == path


def test_a_wrong_archive_is_refused(tmp_path, monkeypatch, tiny_table):
    monkeypatch.setattr(download_data, "_download_archive",
                        lambda name, archive, archive_hash: archive.write_bytes(tiny_table[:-20]))
    with pytest.raises(RuntimeError, match="Checksum mismatch"):
        download_data.ensure_table("tiny", tmp_path)
    assert not (tmp_path / "tiny.csv").exists()


def test_a_changed_csv_is_refused_and_downloaded_again(tmp_path, monkeypatch, tiny_table):
    (tmp_path / "tiny.csv").write_bytes(CSV + b"tampered\n")
    monkeypatch.setattr(download_data, "_download_archive",
                        lambda name, archive, archive_hash: archive.write_bytes(tiny_table))
    assert download_data.ensure_table("tiny", tmp_path).read_bytes() == CSV


@pytest.mark.parametrize("leftover", [False, True])
@pytest.mark.parametrize("primary", ["truncated", "connection breaks", "connection reset", "server unreachable"])
def test_mirror_is_used_when_the_official_download_fails(tmp_path, monkeypatch, primary, leftover):
    """The real _fetch runs here: only urlopen is replaced."""
    good = bytes(range(256)) * 20 + bytes(reversed(range(256))) * 20     # the two halves differ: their order matters
    half = len(good) // 2
    requested = []
    breaks_with = {"truncated": None,                                             # the body simply ends too early
                   "connection breaks": http.client.IncompleteRead(b""),         # an HTTPException, not an OSError
                   "connection reset": ConnectionResetError("reset by peer")}    # an OSError, not a URLError

    class Response(io.BytesIO):
        """A response body that ends after its bytes, or breaks with ``error`` as a lost connection does."""

        def __init__(self, body, error=None):
            super().__init__(body)
            self.error = error

        def read(self, size=-1):
            data = super().read(size)
            if not data and self.error is not None:
                raise self.error
            return data

    def fake_urlopen(request, timeout=None):
        url = request.full_url
        requested.append(url)
        if url.startswith(download_data.PRIMARY_URL.split("{")[0]):
            if primary == "server unreachable":
                raise urllib.error.URLError("no route to host")           # _fetch has not created the file yet
            return Response(good[:17], error=breaks_with[primary])        # 17 bytes arrive, then the transfer ends
        return Response(good[:half] if url.endswith("partaa") else good[half:])

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    archive = tmp_path / "pai_job_table.tar.gz"
    if leftover:
        archive.write_bytes(b"left over from an interrupted run")
    download_data._download_archive("pai_job_table", archive, sha(good))
    assert archive.read_bytes() == good
    assert len(requested) == 1 + len(download_data.MIRROR_FILES["pai_job_table"])


def test_a_good_official_download_replaces_a_leftover_and_the_mirror_is_not_used(tmp_path, monkeypatch):
    good, requested = b"the archive", []

    def fake_urlopen(request, timeout=None):
        requested.append(request.full_url)
        return io.BytesIO(good)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    archive = tmp_path / "pai_job_table.tar.gz"
    archive.write_bytes(b"left over from an interrupted run")
    download_data._download_archive("pai_job_table", archive, sha(good))
    assert archive.read_bytes() == good
    assert requested == [download_data.PRIMARY_URL.format(name="pai_job_table")]


def test_a_wrong_csv_inside_a_verified_archive_is_refused(tmp_path, monkeypatch):
    archive = make_archive("tiny.csv")
    monkeypatch.setattr(download_data, "TABLES", {"tiny": (sha(archive), sha(b"some other content"))})
    monkeypatch.setattr(download_data, "_download_archive", lambda name, path, archive_hash: path.write_bytes(archive))
    with pytest.raises(RuntimeError, match="after extraction"):
        download_data.ensure_table("tiny", tmp_path)
