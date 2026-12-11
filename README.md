# Mini-Shazam

A small implementation of the Shazam audio recognition algorithm, based on:

- [How does Shazam work](https://web.archive.org/web/20230215010310/http://coding-geek.com/how-shazam-works/) by Coding Geek
- [An Industrial-Strength Audio Search Algorithm](https://www.ee.columbia.edu/~dpwe/papers/Wang03-shazam.pdf), the original Shazam paper by Avery Wang (2003)

## How It Works

1. **Spectrogram**: the audio is converted into a time/frequency graph.
2. **Peaks**: only the loudest points are kept, forming a "constellation map".
3. **Fingerprints**: peaks are paired (an anchor point with points in a target zone after it) and each pair is hashed into a fingerprint.
4. **Matching**: fingerprints of a recorded clip are looked up in the database. The song whose matches line up consistently in time is the result.

## Tech Used

- **JAX**: core audio processing and fingerprinting
- **Django**: backend and frontend
- **Docker / Docker Compose**: to run the app

## How to Use

Make sure [Docker](https://www.docker.com/) is installed, then run:

```bash
docker compose up
```

Open **http://localhost:8000** in your browser.
