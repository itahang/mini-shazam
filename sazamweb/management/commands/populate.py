import asyncio
import time

import jax.numpy as jnp
from django.core.management.base import BaseCommand
from tqdm.asyncio import tqdm

from sazam.utils import *
from sazamweb.models import *

folder_path = "/sazam/songs"


async def main():
    jnp.asarray(0)  # dummy variable for jax to preallocate
    files = get_files(folder_path)
    sem = asyncio.Semaphore(8)
    print("---Processing files---")
    t0 = time.perf_counter()
    results: list[tuple[SongFile, np.ndarray, np.ndarray]] = await tqdm.gather(
        *(fingerprint_song(f, sem) for f in files),
        desc="Fingerprinting",
        unit="song",
    )
    elapsed = time.perf_counter() - t0
    ok = [r for r in results if r is not None]

    print(
        f"{len(ok)}/{len(files)} songs in {elapsed:.1f} s "
        f"({elapsed / max(len(ok), 1):.2f} s per song)"
    )
    print("\n\n\n--------------")

    for result in results:
        if result is not None:
            print(result[0].model_dump_json())


class Command(BaseCommand):
    def handle(self, *args, **options):
        asyncio.run(main())
