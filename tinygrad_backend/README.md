# tinygrad backend (experimental, opt-in)

AvatarVoice with **every model running on [tinygrad](https://github.com/tinygrad/tinygrad)**: speech recognition,
turn-taking, the LLM, text-to-speech, the talking head and the portrait crop. The same model code runs on an Apple
GPU (Metal) or an NVIDIA GPU, and should run on any other tinygrad device (AMD, ...).

**Nothing here changes the normal app.** `install.sh`, the `avatarvoice` command and the MLX (macOS) and CUDA (Linux)
backends don't use this directory. AvatarVoice's own environment and lock file are untouched: the tinygrad side has
its own environment, `tinygrad_backend/.venv`. The backend only runs when you start it with the launcher below
(which sets `AF_BACKEND=tinygrad` for the web server).

| Model | tinygrad port |
|---|---|
| Parakeet TDT 0.6B v2 (speech recognition) | [parakeet-tinygrad](https://github.com/johnrobinsn/parakeet-tinygrad) |
| Silero VAD v6 + Smart Turn v3.2 (turn-taking) | [turn-tinygrad](https://github.com/johnrobinsn/turn-tinygrad) |
| Qwen3-4B-Instruct-2507, GGUF Q4_0 (chat) | tinygrad's built-in `tinygrad.llm` server |
| Phonon 31M (text-to-speech) | [phonon-tinygrad](https://github.com/johnrobinsn/phonon-tinygrad) |
| AvatarForcing: wav2vec2, flow transformer, 512² decoder (talking head) | [avatarforcing-tinygrad](https://github.com/johnrobinsn/avatarforcing-tinygrad) |
| S3FD (portrait crop) | [s3fd-tinygrad](https://github.com/johnrobinsn/s3fd-tinygrad) |

## Setup

1. An AvatarVoice git checkout with its models (the `install.sh` install isn't tested with this backend):
   ```bash
   git clone --recurse-submodules https://github.com/johnrobinsn/AvatarVoice.git
   cd AvatarVoice
   uv sync
   uv run python scripts/download_models.py
   ```
2. The model ports, checked out **next to** AvatarVoice (or set `AF_TINYGRAD_MODELS` to their parent directory):
   ```bash
   cd ..   # AvatarVoice's parent directory
   for m in parakeet turn phonon avatarforcing s3fd; do git clone https://github.com/johnrobinsn/$m-tinygrad.git; done
   ```
3. The tinygrad environment (tinygrad master, pinned):
   ```bash
   cd AvatarVoice
   uv sync --project tinygrad_backend
   ```
   Run everything below from the `AvatarVoice` directory.

## Run

```bash
uv run python -m tinygrad_backend.launch --profile metal           # everything on the Mac's GPU
uv run python -m tinygrad_backend.launch --profile gpu --dev AMD   # any other tinygrad device (AMD, NV, CUDA, ...)
uv run python -m tinygrad_backend.launch --profile nvidia          # everything on an RTX 5090 eGPU on macOS
```

Then open http://localhost:8082. Logs: `logs/tinygrad-*.log` (the web server's own log is `logs/server.log`, as usual).
Ctrl-C stops everything.

**The first start on a machine is slow.** Every service searches for fast kernels (tinygrad's BEAM search) and
captures a graph for every input shape it can meet, before it accepts requests. That takes tens of minutes the first
time on an M5. The results are cached (tinygrad's cache: `~/Library/Caches/tinygrad` on macOS, `~/.cache/tinygrad` on Linux), and later starts take ~90 s. The first reply or two
after a start are also slower, while shapes the warm-up doesn't cover are compiled.

### Profiles

- `metal`: three processes share the Mac's GPU: speech (STT, turn-taking, TTS), avatar (portrait crop, wav2vec2,
  the talking head), and tinygrad's own OpenAI-compatible LLM server.
- `gpu --dev <DEVICE>`: the same layout on any tinygrad device. **Only tested with `--dev METAL`.** On a new device,
  run each model port's parity tests with `DEV=<DEVICE>` first: they show quickly whether the models are right on it.
- `nvidia`: an RTX 5090 in a Thunderbolt dock on macOS, through tinygrad's user-space NVIDIA driver (TinyGPU). It needs
  an older tinygrad (commit `33cd373a`; master dropped the macOS eGPU path) in its own environment
  (`AF_TINYGRAD_NV_PYTHON`, default `~/.venvs/tinygrad-egpu/bin/python`), `DEV=NV:CC` with nvcc via a Docker shim, and
  it runs every model in **one** process (the driver allows only one). See `nv_slab.py` and `service.py` for the
  workarounds. A 5090 in a normal Linux box doesn't need any of this: use `--profile gpu --dev NV`.

## How it fits into AvatarVoice

```
voicechat/server.py (AvatarVoice's own environment, AF_BACKEND=tinygrad)
   │  same sessions, WebRTC, rings, reply pipeline, avatar worker loop as the MLX backend
   │  model calls go over Unix sockets (rpc.py):
   ├── service.py --models stt,turn,tts      (tinygrad environment)
   ├── service.py --models face,feats,avatar (tinygrad environment)
   └── tinygrad.llm --serve                  (tinygrad environment, OpenAI-compatible)
```

- `app.py` builds what `voicechat/server.py` expects (STT, TTS, VAD worker, avatar worker, portrait crop), with the
  same interfaces as the MLX backend's. `server.py` calls it only when `AF_BACKEND=tinygrad`.
- `tts.py`, `stt.py`, `avatar_worker_tiny.py` subclass or mirror AvatarVoice's classes, with model calls sent to the
  services. `vad.py`'s `run()` is a copy of `voicechat/vad.py`'s; `tests/test_vad_in_sync.py` fails if they drift.
- `service.py` hosts the models and warms every shape bucket before opening its socket. `launch.py` starts it all.

## Tests

```bash
uv run python tinygrad_backend/tests/test_vad_in_sync.py                       # the VAD copy matches voicechat/vad.py
uv run python -u tinygrad_backend/tests/test_webrtc_client.py --url http://localhost:8082   # a spoken question, end to end
```

The end-to-end client speaks its question with the running tinygrad TTS, sends it as the mic track, and records the
avatar's reply to `results/webrtc_client.mp4`.
