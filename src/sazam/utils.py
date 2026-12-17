import asyncio
from math import gcd
from pathlib import Path

import jax
import numpy as np
import soundfile
from jax import jit
from jax import numpy as jnp
from pydantic import BaseModel, ConfigDict, Field
from scipy import signal
from tinytag import TinyTag

BANDS = [(0, 10), (10, 20), (20, 40), (40, 80), (80, 160), (160, 512)]
TARGET_SR = 11025
NPERSEG = 1024
N_TARGETS = 10
MAX_DT = 16384
HOP = 512

MAX_BIN = BANDS[-1][1] - 1
BIN_BITS = MAX_BIN.bit_length()
DT_BITS = (MAX_DT - 1).bit_length()

T_SHIFT = DT_BITS
A_SHIFT = DT_BITS + BIN_BITS
HASH_BITS = DT_BITS + 2 * BIN_BITS

ALPHA = 0.8


class SongFile(BaseModel):
    model_config = ConfigDict(from_attributes=True, arbitrary_types_allowed=True)
    artist: str | None
    title: str | None
    album: str | None
    duration: float | None
    data: jax.Array = Field(exclude=True)
    sr: int
    cover: bytes | None = Field(default=None, exclude=True)
    cover_mime: str = ""


AUDIO_EXTS = {
    ".wav",
    ".flac",
    ".ogg",
    ".mp3",
}


def down_sample(audio: np.ndarray, sr: int, target_sr=TARGET_SR):
    if sr == target_sr:
        return audio
    g = gcd(target_sr, sr)
    return signal.resample_poly(audio, target_sr // g, sr // g)


def get_files(folder_path: str) -> list[str]:
    return [
        str(p)
        for p in Path(folder_path).rglob("*")
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS
    ]


def _load(path: str) -> SongFile:
    data, sr = soundfile.read(path, dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    tag = TinyTag.get(path, image=True)
    image = tag.images.any
    return SongFile(
        artist=tag.artist,
        title=tag.title,
        album=tag.album,
        duration=tag.duration,
        data=jnp.asarray(down_sample(data, sr)),
        sr=TARGET_SR,
        cover=image.data if image else None,
        cover_mime=(image.mime_type or "") if image else "",
    )


# Data will alreay be downsampled and store in GPU side
async def open_song(path: str, sem: asyncio.Semaphore) -> SongFile:
    async with sem:
        return await asyncio.to_thread(_load, path)


# GPU Side
@jit
def _band_peaks(mag: jax.Array, alpha: float) -> tuple[jax.Array, jax.Array]:
    bins_cols, mags_cols = [], []
    for s, e in BANDS:
        band = mag[s:e, :]
        bins_cols.append(s + jnp.argmax(band, axis=0))
        mags_cols.append(jnp.max(band, axis=0))
    win_bins = jnp.stack(bins_cols, axis=1)
    win_mags = jnp.stack(mags_cols, axis=1)
    band_means = win_mags.mean(axis=0)
    keep = win_mags > (alpha * band_means)
    return win_bins, keep


def get_peaks(mag: jax.Array, alpha=ALPHA):
    """Returns (frames, bins) of the surviving peaks, sorted by frame."""
    win_bins, keep = _band_peaks(mag, alpha)
    t_idx, band_idx = jnp.nonzero(keep)
    bins = win_bins[t_idx, band_idx]
    return t_idx, bins


@jit
def hash_all(pre_hash: jax.Array):
    m = pre_hash.shape[0] - N_TARGETS
    idx = jnp.arange(m)[:, None] + jnp.arange(N_TARGETS + 1)[None, :]
    segments = pre_hash[idx]
    return jax.vmap(hash_it)(segments)


def hash_it(segment: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    anchor = segment[0]
    target = segment[1:]

    a_frame, a_bin = anchor[0].astype(jnp.uint32), anchor[1].astype(jnp.uint32)
    t_bin = target[:, 1].astype(jnp.uint32)
    dt = target[:, 0].astype(jnp.uint32) - a_frame

    h = (a_bin << A_SHIFT) | (t_bin << T_SHIFT) | dt
    valid = (dt > 0) & (dt < MAX_DT)
    return h, valid, a_frame


def fingerprint(mono, sr_down, alpha=ALPHA) -> tuple[np.ndarray, np.ndarray]:
    """Audio file -> list of (hash, anchor_frame)."""

    _, _, Zxx = signal.stft(mono, fs=sr_down, nperseg=NPERSEG, noverlap=NPERSEG - HOP)
    mag = np.abs(Zxx)

    t_idx, bins = get_peaks(mag, alpha)
    pre_hash = jnp.column_stack([t_idx, bins])

    h, valid, a_frame = hash_all(jnp.asarray(pre_hash))
    valid = np.asarray(valid)
    hashes = np.asarray(h)[valid].astype(np.int64)
    frames = np.repeat(np.asarray(a_frame), N_TARGETS).reshape(-1, N_TARGETS)[valid]

    return hashes, frames


# async def fingerprint_song(path: str, sem: asyncio.Semaphore)->tuple[SongFile,np.ndarray,np.ndarray]:
#     """path,semaphore -> list of (hash, anchor_frame)."""
#     async with sem:
#         song = await asyncio.to_thread(_load, path)
#         hashes,frames= await asyncio.to_thread(fingerprint, song.data, song.sr)
#         print(f"{path} completed")
#         return song,hashes,frames


async def fingerprint_song(path, sem) -> tuple[SongFile, np.ndarray, np.ndarray] | None:
    async with sem:
        try:
            song = await asyncio.to_thread(_load, path)
            hashes, frames = await asyncio.to_thread(fingerprint, song.data, song.sr)
            return song, hashes, frames
        except Exception as e:
            print(f"FAILED {path}: {e}")
            return None
