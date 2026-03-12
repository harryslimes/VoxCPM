#!/usr/bin/env python3
"""
Low-latency LAN TTS server for VoxCPM.

Features:
- Preloads VoxCPM once at startup
- Optional startup prompt-cache for faster voice cloning
- /tts returns full WAV
- /tts_stream streams raw PCM16 chunks (best for low latency)
"""

from __future__ import annotations

import argparse
import asyncio
import io
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from voxcpm import VoxCPM


class TTSRequest(BaseModel):
    text: str = Field(min_length=1)
    cfg_value: float = Field(default=2.0, ge=0.1, le=10.0)
    inference_timesteps: int = Field(default=10, ge=1, le=100)
    normalize: bool = False


class ServerState:
    def __init__(self) -> None:
        self.model: VoxCPM | None = None
        self.prompt_cache: dict[str, Any] | None = None
        self.sample_rate: int = 0
        self.lock = threading.Lock()


def _load_prompt_text(args: argparse.Namespace) -> str | None:
    if args.prompt_text and args.prompt_text_file:
        raise ValueError("Use either --prompt-text or --prompt-text-file, not both.")
    if args.prompt_text:
        return args.prompt_text.strip()
    if args.prompt_text_file:
        return Path(args.prompt_text_file).read_text(encoding="utf-8").strip()
    return None


def _validate_prompt_args(args: argparse.Namespace) -> None:
    has_wav = bool(args.prompt_wav)
    has_text = bool(args.prompt_text) or bool(args.prompt_text_file)
    if has_wav != has_text:
        raise ValueError("Prompt cloning needs both --prompt-wav and prompt text (--prompt-text or --prompt-text-file).")


def _tensor_to_float32_np(audio_tensor: Any) -> np.ndarray:
    arr = audio_tensor.detach().cpu().numpy()
    return np.asarray(arr, dtype=np.float32).reshape(-1)


def _to_pcm16_bytes(audio: np.ndarray) -> bytes:
    pcm16 = np.clip(audio, -1.0, 1.0)
    pcm16 = (pcm16 * 32767.0).astype("<i2")
    return pcm16.tobytes()


def _wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, audio, sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def create_app(args: argparse.Namespace) -> FastAPI:
    state = ServerState()
    prompt_text = _load_prompt_text(args)

    app = FastAPI(title="VoxCPM LAN Server", version="1.0")

    @app.on_event("startup")
    def _startup() -> None:
        print("Loading VoxCPM model...")
        t0 = time.perf_counter()
        state.model = VoxCPM.from_pretrained(
            hf_model_id=args.model_id,
            load_denoiser=False,
            optimize=not args.no_optimize,
        )
        state.sample_rate = int(state.model.tts_model.sample_rate)
        print(f"Model loaded in {time.perf_counter() - t0:.2f}s, sample_rate={state.sample_rate}")

        if args.prompt_wav:
            print(f"Building prompt cache from: {args.prompt_wav}")
            t1 = time.perf_counter()
            state.prompt_cache = state.model.tts_model.build_prompt_cache(
                prompt_text=prompt_text,
                prompt_wav_path=args.prompt_wav,
            )
            print(f"Prompt cache ready in {time.perf_counter() - t1:.2f}s")

    def _normalize_text_if_needed(text: str, normalize: bool) -> str:
        if not normalize:
            return text
        assert state.model is not None
        if state.model.text_normalizer is None:
            from voxcpm.utils.text_normalize import TextNormalizer

            state.model.text_normalizer = TextNormalizer()
        return state.model.text_normalizer.normalize(text)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "ok": state.model is not None,
            "sample_rate": state.sample_rate,
            "prompt_cached": state.prompt_cache is not None,
        }

    @app.post("/tts")
    async def tts(req: TTSRequest) -> Response:
        if state.model is None:
            raise HTTPException(status_code=503, detail="Model not initialized")

        text = _normalize_text_if_needed(req.text.strip(), req.normalize)
        if not text:
            raise HTTPException(status_code=400, detail="Empty text")

        with state.lock:
            if state.prompt_cache is not None:
                audio_tensor, _, _ = state.model.tts_model.generate_with_prompt_cache(
                    target_text=text,
                    prompt_cache=state.prompt_cache,
                    inference_timesteps=req.inference_timesteps,
                    cfg_value=req.cfg_value,
                    retry_badcase=False,
                )
            else:
                audio_tensor = state.model.generate(
                    text=text,
                    prompt_wav_path=None,
                    prompt_text=None,
                    cfg_value=req.cfg_value,
                    inference_timesteps=req.inference_timesteps,
                    normalize=False,
                    denoise=False,
                    retry_badcase=False,
                )

        if isinstance(audio_tensor, np.ndarray):
            audio = audio_tensor.astype(np.float32).reshape(-1)
        else:
            audio = _tensor_to_float32_np(audio_tensor)

        wav = _wav_bytes(audio, state.sample_rate)
        return Response(
            content=wav,
            media_type="audio/wav",
            headers={"X-Sample-Rate": str(state.sample_rate)},
        )

    @app.post("/tts_stream")
    async def tts_stream(req: TTSRequest) -> StreamingResponse:
        if state.model is None:
            raise HTTPException(status_code=503, detail="Model not initialized")

        text = _normalize_text_if_needed(req.text.strip(), req.normalize)
        if not text:
            raise HTTPException(status_code=400, detail="Empty text")

        async def stream_iter():
            with state.lock:
                start = time.perf_counter()
                first = None
                if state.prompt_cache is not None:
                    chunk_iter = state.model.tts_model.generate_with_prompt_cache_streaming(
                        target_text=text,
                        prompt_cache=state.prompt_cache,
                        inference_timesteps=req.inference_timesteps,
                        cfg_value=req.cfg_value,
                        retry_badcase=False,
                    )
                    for chunk_tensor, _, _ in chunk_iter:
                        if first is None:
                            first = time.perf_counter() - start
                            print(f"TTFA: {first:.3f}s")
                        yield _to_pcm16_bytes(_tensor_to_float32_np(chunk_tensor))
                        await asyncio.sleep(0)
                else:
                    chunk_iter = state.model.generate_streaming(
                        text=text,
                        prompt_wav_path=None,
                        prompt_text=None,
                        cfg_value=req.cfg_value,
                        inference_timesteps=req.inference_timesteps,
                        normalize=False,
                        denoise=False,
                        retry_badcase=False,
                    )
                    for chunk in chunk_iter:
                        if first is None:
                            first = time.perf_counter() - start
                            print(f"TTFA: {first:.3f}s")
                        yield _to_pcm16_bytes(np.asarray(chunk, dtype=np.float32).reshape(-1))
                        await asyncio.sleep(0)

        headers = {
            "X-Sample-Rate": str(state.sample_rate),
            "X-Audio-Format": "s16le",
            "Cache-Control": "no-store",
        }
        return StreamingResponse(stream_iter(), media_type="application/octet-stream", headers=headers)

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Low-latency VoxCPM LAN server")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8999, help="Bind port (default: 8999)")
    parser.add_argument("--model-id", default="openbmb/VoxCPM1.5", help="HF model id or local model path")
    parser.add_argument("--prompt-wav", default="", help="Reference wav for fixed voice cloning")
    parser.add_argument("--prompt-text", default="", help="Transcript for prompt wav")
    parser.add_argument("--prompt-text-file", default="", help="Path to transcript file for prompt wav")
    parser.add_argument("--workers", type=int, default=1, help="Uvicorn worker count (default: 1)")
    parser.add_argument("--no-optimize", action="store_true", help="Disable VoxCPM optimize/warmup")
    parser.add_argument("--log-level", default="info", help="Uvicorn log level")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _validate_prompt_args(args)
    app = create_app(args)
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        workers=args.workers,
        log_level=args.log_level,
    )


if __name__ == "__main__":
    main()
