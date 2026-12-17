import asyncio
import cProfile
import pstats
import threading
from pathlib import Path

from sazam import utils

folder_path = "/sazam/songs"


async def main():
    files = utils.get_files(folder_path)
    sem = asyncio.Semaphore(8)
    results = await asyncio.gather(*(utils.fingerprint_song(f, sem) for f in files))
    return dict(zip(files, results))


# OUT_DIR = Path("profiles")
# OUT_DIR.mkdir(exist_ok=True)

# thread_profiles: list[cProfile.Profile] = []
# _profile_lock = threading.Lock()
# _orig_load = utils._load


# def _profiled_load(path: str):
#     with _profile_lock:  # only one profiler can be active at a time on 3.12
#         pr = cProfile.Profile()
#         pr.enable()
#         try:
#             return _orig_load(path)
#         finally:
#             pr.disable()
#             thread_profiles.append(pr)


# utils._load = _profiled_load

# asyncio.run(main())

# if thread_profiles:
#     merged = pstats.Stats(thread_profiles[0])
#     for p in thread_profiles[1:]:
#         merged.add(p)
#     merged.dump_stats(OUT_DIR / "workers.prof")
