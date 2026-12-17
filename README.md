# Mini-Shazam

A lightweight implementation of the [Shazam](https://www.shazam.com/) audio fingerprinting and recognition algorithm, based on:

- [How Does Shazam Work?](https://web.archive.org/web/20230215010310/http://coding-geek.com/how-shazam-works/) by Coding Geek.
- [An Industrial-Strength Audio Search Algorithm](https://www.ee.columbia.edu/~dpwe/papers/Wang03-shazam.pdf) by Avery Li-Chun Wang (2003), the original Shazam paper.

## How It Works

1. **Spectrogram Generation:** Audio is transformed into a time-frequency representation using the Short-Time Fourier Transform (STFT).
2. **Peak Detection:** The strongest points in the spectrogram are selected to form a constellation map.
3. **Fingerprint Generation:** Each peak (anchor) is paired with nearby peaks in time. These pairs are encoded into compact hashes.
4. **Matching:** Fingerprints from a recorded audio clip are queried against the database. The matching song is identified by finding consistent time offsets among matching fingerprints.

## Tech Stack

- **JAX:** Audio processing and fingerprint generation, with GPU acceleration support.
- **Django:** Backend and web interface.
- **PostgreSQL:** Persistent storage for songs and audio fingerprints.
- **Docker Compose:** Application orchestration and deployment.

## Getting Started

Make sure [Docker](https://www.docker.com/) is installed.

Start the application:

```bash
docker compose up
```

If you have an NVIDIA GPU that supports CUDA 12 and the NVIDIA Container Toolkit installed, use the GPU configuration instead:

```bash
docker compose -f compose.yaml -f compose.gpu.yaml up
```

## Adding Songs

Place your audio files (`.mp3`, `.wav`, `.flac`, or `.ogg`) in the `songs/` directory.

With the application running, open another terminal and apply the database migrations:

```bash
docker compose exec app uv run manage.py migrate
```

Then index the songs:

```bash
docker compose exec app uv run manage.py populate
```

The indexing process generates audio fingerprints and stores them in PostgreSQL.

## Usage

Open [http://localhost:8000](http://localhost:8000) in your browser.

You can identify a song by either:

- Uploading an audio clip.
- Recording a 10-second sample using your microphone.

## Notes

I built this project using JAX to take advantage of its vectorized operations and GPU acceleration capabilities.

The indexing pipeline also uses `asyncio` to process multiple songs concurrently, allowing audio processing and database operations to overlap.
