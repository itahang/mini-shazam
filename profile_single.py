import cProfile
from pathlib import Path

from sazam import utils

PATH = "/sazam/songs/good kid, m.A.A.d city (2013)/Kendrick Lamar - good kid, m.A.A.d city - 07 - good kid.flac"

OUT_DIR = Path("profiles")
OUT_DIR.mkdir(exist_ok=True)

with cProfile.Profile() as pr:
    utils._load(PATH)
pr.dump_stats(OUT_DIR / "load.prof")

with cProfile.Profile() as pr2:
    utils.get_files("/sazam/songs")
pr2.dump_stats(OUT_DIR / "get_files.prof")
