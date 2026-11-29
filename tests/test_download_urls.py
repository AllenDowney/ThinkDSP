"""Check that every file the notebooks download from this repo exists on GitHub.

The notebooks fetch thinkdsp.py, sound files and datasets from
https://github.com/AllenDowney/ThinkDSP/raw/master/... at run time.  CI only
executes some of the notebooks, so a missing file (e.g. a WAV that was never
committed) would otherwise go unnoticed until a reader hits it on Colab.
"""

import json
import re
import subprocess
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
URL_PATTERN = re.compile(r"https://github\.com/AllenDowney/ThinkDSP/raw/[^\s\"'\\)]+")

# Notebooks readers run.  Not code/ (frozen first-edition copies, kept for
# reading only, with their original download URLs) or split/ (old work files).
NOTEBOOK_GLOBS = ["nb/*.ipynb", "soln/*.ipynb", "examples/*.ipynb"]


def tracked_notebooks():
    """Notebooks committed to the repo (local, untracked ones are skipped)."""
    out = subprocess.run(
        ["git", "ls-files", *NOTEBOOK_GLOBS],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return [ROOT / line for line in out.stdout.splitlines()]


def notebook_urls():
    """URLs in code cells (downloads) and markdown cells (e.g. images)."""
    urls = set()
    for path in tracked_notebooks():
        notebook = json.loads(path.read_text(encoding="utf-8"))
        for cell in notebook["cells"]:
            urls.update(URL_PATTERN.findall("".join(cell["source"])))
    return sorted(urls)


URLS = notebook_urls()


def test_found_urls():
    assert len(URLS) > 10, "expected the notebooks to download files from this repo"


@pytest.mark.parametrize("url", URLS)
def test_url_exists(url):
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request, timeout=30) as response:
        assert response.status == 200, url
