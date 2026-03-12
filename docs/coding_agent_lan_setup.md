# VoxCPM LAN Deployment Handoff (for Coding Agent)

## Goal
Deploy a low-latency VoxCPM voice-clone server on another machine in the same LAN, using:
- prompt audio: `her_prompt.wav`
- prompt transcript: `her_prompt.txt`
- streaming endpoint for minimum latency

## Source Repo Baseline
This repo already contains the server implementation:
- `scripts/lan_tts_server.py`
- `her_prompt.wav`
- `her_prompt.txt`

## Required Outcome
Bring up a reachable LAN API on target host:
- `GET /health`
- `POST /tts` (returns WAV)
- `POST /tts_stream` (returns raw PCM16 chunks for low-latency playback)

## Deploy Steps
1. Copy repo (or just required files) to target machine with NVIDIA GPU.
2. Create/activate Python env (3.10+).
3. Install deps from repo:
   - `pip install -e .`
4. Start server:
   - `python scripts/lan_tts_server.py --host 0.0.0.0 --port 8999 --prompt-wav her_prompt.wav --prompt-text-file her_prompt.txt`
5. Open firewall for TCP 8999 on target machine.

## LAN Validation
From a different machine on LAN:

Health:
```bash
curl http://<TARGET_IP>:8999/health
```

WAV response:
```bash
curl -X POST http://<TARGET_IP>:8999/tts \
  -H "Content-Type: application/json" \
  -d '{"text":"This is a LAN deployment test.","cfg_value":2.0,"inference_timesteps":10}' \
  --output test.wav
```

Low-latency stream playback:
```bash
curl -N -X POST http://<TARGET_IP>:8999/tts_stream \
  -H "Content-Type: application/json" \
  -d '{"text":"Streaming test over LAN.","cfg_value":2.0,"inference_timesteps":8}' \
| ffplay -nodisp -autoexit -f s16le -ar 44100 -ac 1 -i -
```

## Latency Tuning Guidance
- Keep process warm (do not restart between requests).
- Use `/tts_stream` for interactive playback.
- Keep `workers=1`.
- Start with `inference_timesteps=8`.
- If needed:
  - lower to `6` for speed
  - raise to `10-12` for quality
- Prefer wired Ethernet on both server/client.

## Optional Hardening
- Restrict service to LAN only (no WAN/NAT exposure).
- Add reverse proxy auth if multiple users share LAN.
- Add systemd unit for auto-restart on boot.

## Acceptance Criteria
- `GET /health` returns `{"ok": true, ...}` from another LAN machine.
- `/tts` returns a playable WAV.
- `/tts_stream` begins playback quickly (sub-second TTFA on warm server expected on high-end GPU).
- Voice matches `her_prompt.wav` timbre.
