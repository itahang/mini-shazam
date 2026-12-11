import asyncio
from pathlib import Path

import jax
import soundfile
from jax import numpy as jnp
from pydantic import BaseModel, ConfigDict, Field
from tinytag import TinyTag


class SongFile(BaseModel):
    model_config = ConfigDict(from_attributes=True, arbitrary_types_allowed=True)

    artist: str | None
    title: str | None
    album: str | None
    duration: float | None
    data: jax.Array = Field(exclude=True)
    sr: int


AUDIO_EXTS = {".wav", ".flac", ".ogg", ".mp3"}


def get_files(folder_path: str) -> list[str]:
    return [
        str(p)
        for p in Path(folder_path).rglob("*")
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS
    ]

def _load(path: str) -> SongFile:
    data, sr = soundfile.read(path, dtype="float32")
    if data.ndim >1:
        data = data.mean(axis=1)
    tag = TinyTag.get(path)
    return SongFile(
        artist=tag.artist,
        title=tag.title,
        album=tag.album,
        duration=tag.duration,
        data=jnp.asarray(data),
        sr=sr,
    )


async def open_song(path: str, sem: asyncio.Semaphore) -> SongFile:
    async with sem:
        return await asyncio.to_thread(_load, path)
