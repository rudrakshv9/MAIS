import hashlib
import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path


REQUIRED_FILES = (
    Path("models/detector_best.pt"),
    Path("models/classifier_best.pt"),
    Path("models/class_names.json"),
)

EXPECTED_SHA256 = (
    "1e9014ed947979b26f646d3d680c3ec03a8ef1300fddee820ad70a95f0563c23"
)

CACHE_DIR = Path(tempfile.gettempdir()) / "mais-v1.0.0-artifacts"


def _is_complete(directory):
    return all((directory / item).is_file() for item in REQUIRED_FILES)


def _safe_extract(archive, destination):
    destination = destination.resolve()

    for member in archive.infolist():
        target = (destination / member.filename).resolve()

        if target != destination and destination not in target.parents:
            raise ValueError("Unsafe path found in model archive.")

    archive.extractall(destination)


def ensure_artifacts(local_artifact_dir, release_url=None):
    """Use local artifacts or download and cache the release archive."""

    local_dir = Path(local_artifact_dir).expanduser()

    if _is_complete(local_dir):
        return local_dir

    release_url = release_url or os.environ.get("RELEASE_URL")

    if not release_url:
        raise RuntimeError(
            "Model artifacts are missing and RELEASE_URL is not configured."
        )

    if _is_complete(CACHE_DIR):
        return CACHE_DIR

    staging = Path(tempfile.mkdtemp(prefix="mais-artifacts-"))

    try:
        archive_path = staging / "release.zip"

        request = urllib.request.Request(
            release_url,
            headers={"User-Agent": "MAIS-Streamlit-App"},
        )

        with urllib.request.urlopen(request, timeout=180) as response:
            with archive_path.open("wb") as output:
                shutil.copyfileobj(response, output)

        # Verify archive integrity
        sha256 = hashlib.sha256()

        with archive_path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                sha256.update(chunk)

        if sha256.hexdigest() != EXPECTED_SHA256:
            raise RuntimeError("Model archive SHA256 verification failed.")

        extracted = staging / "extracted"
        extracted.mkdir()

        with zipfile.ZipFile(archive_path, "r") as archive:
            _safe_extract(archive, extracted)

        candidates = [extracted]
        candidates.extend(
            path.parent.parent
            for path in extracted.rglob("detector_best.pt")
        )

        source = next(
            (path for path in candidates if _is_complete(path)),
            None,
        )

        if source is None:
            raise FileNotFoundError(
                "Release archive does not contain all required model files."
            )

        replacement = staging / "ready"
        shutil.copytree(source, replacement)

        if CACHE_DIR.exists():
            shutil.rmtree(CACHE_DIR)

        shutil.move(str(replacement), str(CACHE_DIR))

        if not _is_complete(CACHE_DIR):
            raise RuntimeError("Model extraction was incomplete.")

        return CACHE_DIR

    except zipfile.BadZipFile as exc:
        raise RuntimeError(
            "Downloaded model archive is not a valid ZIP file."
        ) from exc

    finally:
        shutil.rmtree(staging, ignore_errors=True)
