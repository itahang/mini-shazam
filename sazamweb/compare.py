import io
import subprocess
from collections import Counter, defaultdict

import numpy as np
import soundfile

from sazam.utils import NPERSEG, TARGET_SR, _load, down_sample, fingerprint
from sazamweb.models import Fingerprint, Song


def load_clip(raw: bytes) -> np.ndarray | None:
    try: 
        data, sr = soundfile.read(io.BytesIO(raw), dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        return down_sample(data, sr)

    except Exception as e:
        print(f"Fail to read sound {e}")


def identify(clip, sr, top=3):
    """clip: mono audio already at TARGET_SR (same path as indexing)."""
    hashes, frames = fingerprint(clip, sr)
    if len(hashes) == 0:
        return []

    clip_pos = defaultdict(list)
    for h, f in zip(hashes.tolist(), frames.tolist()):
        clip_pos[h].append(f)

    votes = defaultdict(Counter)
    uniq = list(clip_pos)
    for i in range(0, len(uniq), 10_000):
        rows = Fingerprint.objects.filter(fprints__in=uniq[i : i + 10_000]).values_list(
            "fprints", "song_id", "anchor_frame"
        )
        for h, song_id, db_frame in rows.iterator():
            for c in clip_pos[h]:
                votes[song_id][db_frame - c] += 1

    scored = []
    for song_id, cnt in votes.items():
        off, score = max(
            ((o, cnt[o - 1] + cnt[o] + cnt[o + 1]) for o in cnt), key=lambda x: x[1]
        )
        scored.append((score, song_id, off))
    scored.sort(reverse=True)

    songs = Song.objects.select_related("artist").in_bulk(
        [s for _, s, _ in scored[:top]]
    )
    return [
        {
            "title": songs[sid].title,
            "artist": songs[sid].artist.name,
            "score": score,
            "clip_starts_at_s": round(off * NPERSEG / TARGET_SR, 1),
        }
        for score, sid, off in scored[:top]
    ]


if __name__ == "__main__":
    song = _load("songs/man.mp3")
    out = identify(song.data, song.sr)
    for i in out:
        print(i)
