# import cProfile
# from pathlib import Path

from math import gcd

from jax import jit
from jax import numpy as jnp
from scipy import signal

# from jax.scipy import signal

# from sazam import utils

BANDS = [(0, 10), (10, 20), (20, 40), (40, 80), (80, 160), (160, 512)]
TARGET_SR = 11025
NPERSEG = 1024
N_TARGETS = 5
MAX_DT = 16384
PATH = "/sazam/songs/good kid, m.A.A.d city (2013)/Kendrick Lamar - good kid, m.A.A.d city - 07 - good kid.flac"


## CPU Side
def down_sample(audio, sr, target_sr=TARGET_SR):
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sr == target_sr:
        return audio, sr
    g = gcd(target_sr, sr)
    return signal.resample_poly(audio, target_sr // g, sr // g), target_sr


# GPU Side
@jit
def _band_peaks(mag, alpha):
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


def get_peaks(mag, alpha=1.0):
    """Returns (frames, bins) of the surviving peaks, sorted by frame."""
    win_bins, keep = _band_peaks(mag, alpha)
    t_idx, band_idx = jnp.nonzero(jnp.asarray(keep))  # dynamic shape OK outside jit
    bins = jnp.asarray(win_bins)[t_idx, band_idx]
    return t_idx, bins


# song=utils._load(PATH)
# OUT_DIR = Path("profiles")
# OUT_DIR.mkdir(exist_ok=True)

# def wrapper():
#     _, _, Zxx = signal.stft(song.data, fs=song.sr, nperseg=NPERSEG, noverlap=0)
#     mag = jnp.abs(Zxx)
#     get_peaks(mag,1)

# _, _, Zxx = signal.stft(song.data, fs=song.sr, nperseg=NPERSEG, noverlap=0)
# mag = jnp.abs(Zxx)
# get_peaks(mag,1)

# with cProfile.Profile() as pr:
#     wrapper()
# pr.dump_stats(OUT_DIR / "singlefft.prof")
