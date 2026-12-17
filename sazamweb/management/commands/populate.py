import asyncio
import time
from typing import Any

import jax.numpy as jnp
from asgiref.sync import sync_to_async
from django.core.management.base import BaseCommand
from django.db import transaction
from tqdm.asyncio import tqdm

from sazam.utils import *
from sazamweb.models import *
from pathlib import Path


folder_path = Path("songs")


@transaction.atomic
def _populate_db(songF: dict[str, Any], hashes: np.ndarray, frames: np.ndarray):
    artist, _ = Artist.create(ArtistCreate(name=songF["artist"]))

    album = None
    if songF["album"]:
        album, _ = Album.create(
            AlbumCreate(
                name=songF["album"],
                artist_id=artist.artist_id,
                cover=songF.get("cover"),
                cover_mime=songF.get("cover_mime") or "",
            )
        )
        if not album.cover and songF.get("cover"):
            album.cover = songF["cover"]
            album.cover_mime = songF.get("cover_mime") or ""
            album.save(update_fields=["cover", "cover_mime"])

    song, song_created = Song.create(
        SongCreate(
            artist_id=artist.artist_id,
            album_id=album.album_id if album else None,
            title=songF["title"],
            duration=float(songF["duration"]),
        )
    )
    if not song_created:
        if album and not song.album_id:  # pyright: ignore[reportAttributeAccessIssue]
            song.album = album
            song.save(update_fields=["album"])
        return

    for start in range(0, len(hashes), 1000):
        end = start + 1000

        fingerprints = [
            Fingerprint(
                fprints=int(hashes[i]),
                song_id=song.song_id,
                anchor_frame=int(frames[i]),
            )
            for i in range(start, min(end, len(hashes)))
        ]

        Fingerprint.objects.bulk_create(fingerprints)


def populate_db(
    songF: dict[str, str],
    hashes: np.ndarray,
    frames: np.ndarray,
):
    try:
        _populate_db(songF, hashes, frames)
        return True
    except Exception as e:
        print(f"FAILED TO INSERT {songF['title']}: {e}")
        return False


async def worker(paths: asyncio.Queue, out: asyncio.Queue, sem, bar):
    while True:
        try:
            path = paths.get_nowait()
        except asyncio.QueueEmpty:
            return
        result = await fingerprint_song(path, sem)
        bar.update(1)
        if result is not None:
            await out.put(result)


async def writer(out: asyncio.Queue) -> int:

    done = 0
    while (item := await out.get()) is not None:
        song, hashes, frames = item
        songF = song.model_dump()
        songF["artist"] = songF["artist"] or "Unknown"
        songF["title"] = songF["title"] or "Unknown"
        songF["cover"] = song.cover
        ok = await sync_to_async(populate_db, thread_sensitive=True)(
            songF, hashes, frames
        )
        done += ok
    return done


async def main():
    jnp.asarray(0).block_until_ready()
    files = get_files(str(folder_path))
    sem = asyncio.Semaphore(8)

    paths: asyncio.Queue = asyncio.Queue()
    for f in files:
        paths.put_nowait(f)
    out: asyncio.Queue = asyncio.Queue(maxsize=8)

    t0 = time.perf_counter()
    with tqdm(total=len(files), desc="Fingerprinting", unit="song") as bar:
        consumer = asyncio.create_task(writer(out))
        try:
            await asyncio.gather(*(worker(paths, out, sem, bar) for _ in range(8)))
        finally:
            await out.put(None)
        inserted = await consumer

    elapsed = time.perf_counter() - t0
    print(f"{inserted}/{len(files)} songs inserted in {elapsed:.1f} s")


class Command(BaseCommand):
    def handle(self, *args, **options):
        asyncio.run(main())
