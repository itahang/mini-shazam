# Mini-Shazam

A small implementation of the Shazam audio recognition algorithm, based on:

- [How does Shazam work](https://web.archive.org/web/20230215010310/http://coding-geek.com/how-shazam-works/) by Coding Geek
- [An Industrial-Strength Audio Search Algorithm](https://www.ee.columbia.edu/~dpwe/papers/Wang03-shazam.pdf), the original Shazam paper by Avery Wang (2003)

## How It Works

1. **Spectrogram**: the audio is converted into a time-frequency representation.
2. **Peaks**: only the strongest points in each frequency band are kept, forming a "constellation map".
3. **Fingerprints**: each peak (the anchor) is paired with peaks that come after it, and each pair is hashed into a fingerprint.
4. **Matching**: the fingerprints of a recorded clip are looked up in the database. The song whose matches line up consistently in time wins.

## Tech Used

- **JAX**: audio processing and fingerprinting
- **Django**: backend and web interface
- **PostgreSQL**: song and fingerprint storage
- **Docker Compose**: running the app

## Getting Started

Make sure [Docker](https://www.docker.com/) is installed, then run:

```bash
docker compose up
```

If you have an NVIDIA GPU that supports CUDA 12, and the NVIDIA Container Toolkit installed, run this instead:

```bash
docker compose -f compose.yaml -f compose.gpu.yaml up
```

## Adding Songs

Put your audio files (`.mp3`, `.wav`, `.flac` or `.ogg`) in the `songs/` folder. Then, with the app running, open another terminal and index them:

```bash
docker compose exec app uv run manage.py populate
```

## Usage

Open **http://localhost:8000** in your browser, then either upload an audio clip or record 10 seconds with your microphone.

## Notes

I built this with JAX so that parts of the pipeline can run in parallel on a GPU. It also uses `asyncio` to process several songs concurrently while indexing.
