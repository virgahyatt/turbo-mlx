"""MCP server for turbo-engine: image, video, song, sound-effect, upscale and image-to-3D generation on
Apple silicon, served over Streamable HTTP so other machines on the local network can use it."""

from __future__ import annotations

import argparse
import asyncio
import base64
import binascii
import contextlib
import hashlib
import hmac
import json
import logging
import os
import random
import re
import socket
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response

from mcp.server.mcpserver import Context, MCPServer
from mcp.types import CallToolResult, ImageContent, TextContent

from . import catalog, loras as lora_store, models, tagger
from .engine import TERMINAL, EngineManager, Job

log = logging.getLogger("turbo-mlx-mcp")

REPO_ROOT = Path(__file__).resolve().parents[2]
EXT = {catalog.IMAGE: "png", catalog.VIDEO: "mp4", catalog.AUDIO: "wav", catalog.MODEL3D: "glb"}
MAX_INPUT_BYTES = 64 * 1024 * 1024


class Config:
    engine = os.environ.get("TURBO_ENGINE", str(REPO_ROOT / "build/bin/turbo-engine"))
    output_dir = Path(os.environ.get("TURBO_OUTPUT_DIR", str(Path.home() / "TurboMLX" / "outputs"))).expanduser()
    token = os.environ.get("TURBO_MCP_TOKEN") or None
    public_url = os.environ.get("TURBO_PUBLIC_URL") or None
    default_wait = float(os.environ.get("TURBO_WAIT_SECONDS", "600"))
    allow_local_paths = os.environ.get("TURBO_ALLOW_LOCAL_PATHS") == "1"
    # The app's "Save memory" default: on below 64 GB.
    low_memory = os.environ.get("TURBO_LOW_MEMORY", "auto")
    # Cleanup (0 turns each off): the model is unloaded after this many idle minutes; results, uploads
    # and fetched pictures are deleted after this many days, the include_image previews after these minutes.
    idle_unload_minutes = float(os.environ.get("TURBO_IDLE_UNLOAD_MINUTES", "10"))
    keep_days = float(os.environ.get("TURBO_KEEP_DAYS", "7"))
    preview_keep_minutes = float(os.environ.get("TURBO_PREVIEW_KEEP_MINUTES", "60"))


cfg = Config()
# One engine process for every session, started on first use.
engine = EngineManager(cfg.engine, idle_unload_seconds=cfg.idle_unload_minutes * 60)
downloader = models.Downloader()


mcp = MCPServer(
    name="turbo-mlx",
    title="Turbo MLX",
    version="0.1.0",
    instructions=(
        "Local generative media on an Apple-silicon Mac (MLX). Call list_models first: a model must be downloaded "
        "(ask the user, then download_model with confirm=true) before it can generate. Jobs run one at a time on the GPU. Long jobs "
        "(video, songs, big models) may outlast the call: the tool then returns a job_id; poll get_job(job_id). "
        "A finished generation returns just its link (get_job with details=true adds the seed, size and timings); results "
        "and uploads are deleted after a few days (TURBO_KEEP_DAYS), so download what should be kept. To change an existing picture use "
        "edit_image. Input pictures may be URLs of earlier results or http(s) URLs. A local file, or a picture "
        "pasted into the chat, must first be uploaded from its file with this server's upload.sh script "
        "(./upload.sh picture.jpg prints the link to pass, and the picture's width x height; get the script once "
        "with: curl -so upload.sh <server>/upload.sh && chmod +x upload.sh). Never send pictures as base64. "
        "LoRAs: models with loras=true in list_models take `loras` [{\"name\": ..., \"scale\": 0.8}] naming files "
        "from list_loras; put one on the server with ./upload.sh file.safetensors, or download_lora(url). "
        "train_lora makes a new one from 10-40 uploaded pictures (SDXL models; tag_images previews the captions)."
    ),
)


# ---------------------------------------------------------------- helpers

def _lan_ip() -> str:
    with contextlib.suppress(OSError), socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect(("10.255.255.255", 1))  # no packet is sent; picks the outward interface
        return s.getsockname()[0]
    return socket.gethostname()


def _file_url(path: str | Path) -> str:
    return f"{cfg.public_url.rstrip('/')}/files/{Path(path).name}"


UPLOAD_SCRIPT = Path(__file__).with_name("upload.sh")


def _upload_command(file: str = "picture.jpg") -> str:
    """How a client uploads a local picture: this server's upload.sh, which reads the token itself (so agents
    never handle it) and prints the link and the picture's size. Includes how to fetch the script once."""
    base = cfg.public_url.rstrip("/")
    return (f'./upload.sh "{file}"   (prints the link and the picture\'s width x height; if ./upload.sh is missing, '
            f'get it once with: curl -so upload.sh {base}/upload.sh && chmod +x upload.sh)')


def _not_uploaded(ref: str) -> ValueError:
    file = ref[1:] if ref.startswith("@") else ref  # OpenCode's file-mention marker is not part of the name
    return ValueError(f"{ref!r} is a file on your machine, which this server cannot read. Upload it first with: "
                      f"{_upload_command(file)}  -- then pass the link it prints.")


def _low_memory() -> bool:
    if cfg.low_memory in ("1", "true", "yes"):
        return True
    if cfg.low_memory in ("0", "false", "no"):
        return False
    return (engine.info or {}).get("memory", os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) < 64 << 30


def _resolve_model(model_id: str | None, media: str, *, family: str | None = None,
                   edits: bool = False) -> catalog.Model:
    if model_id:
        m = catalog.find(model_id)
        if m.media != media:
            raise ValueError(f"{m.id} makes {m.media}, not {media}")
        if edits and not m.takes_reference_image:
            raise ValueError(f"{m.id} cannot edit pictures")
        return m
    candidates = [m for m in catalog.CATALOG if m.media == media and (family is None or m.family == family)
                  and not m.is_upscaler and (not edits or m.takes_reference_image)]
    installed = [m for m in candidates if models.is_installed(m)]
    if not installed:
        names = ", ".join(m.id for m in candidates)
        what = "image-editing" if edits else media
        raise ValueError(f"no {what} model is downloaded yet. Options: {names}. Ask the user which one to download "
                         "(see list_models for sizes) before calling download_model.")
    return installed[0]


def _require_installed(m: catalog.Model, quality: bool = False) -> None:
    if not models.is_installed(m, quality):
        extra = " with include_quality=true" if quality and models.is_installed(m) else ""
        raise ValueError(f"{m.id} is not downloaded{extra}. It is about {m.size_gb:.0f} GB: ask the user before "
                         f"calling download_model(model_id={m.id!r}, confirm=true"
                         f"{', include_quality=true' if quality else ''}).")


def _snap(value: int, multiple: int) -> int:
    return max(256, min(4096, round(value / multiple) * multiple))


def _check_steps(m: catalog.Model, steps: int | None, quality: bool = False) -> int:
    lo, hi = m.step_range(quality)
    steps = steps or m.default_steps(quality)
    if not lo <= steps <= hi:
        raise ValueError(f"{m.id} takes {lo}-{hi} steps")
    return steps


def _input_image(ref: str) -> str:
    """Turns an http(s) URL, a data: URI, raw base64 or a URL/path of this server's outputs into a local path."""
    ref = ref.strip()
    inputs = cfg.output_dir / "inputs"
    name = f"{time.strftime('%Y%m%d-%H%M%S')}-{os.urandom(6).hex()}"
    # An earlier result or upload, by its URL or bare file name: used in place, nothing is fetched.
    if m := re.fullmatch(r"(?:.*/files/)?([A-Za-z0-9][A-Za-z0-9._-]*)", ref):
        path = cfg.output_dir / m.group(1)
        if path.is_file():
            return str(path)
    if ref.startswith(("http://", "https://")):
        req = urllib.request.Request(ref, headers={"User-Agent": "turbo-mlx-mcp"})
        with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310
            data = r.read(MAX_INPUT_BYTES + 1)
        if len(data) > MAX_INPUT_BYTES:
            raise ValueError("input image is larger than 64 MB")
        path = inputs / f"{name}{_guess_ext(data)}"
        path.write_bytes(data)
        return str(path)
    if ref.startswith("data:"):
        ref = ref.split(",", 1)[1]
    p = Path(ref).expanduser()
    if len(ref) < 1024 and (p.is_absolute() or ref.startswith(("~", "./", "../", "@")) or re.fullmatch(r"[^/\s]+\.(png|jpe?g|webp|heic)", ref, re.I)):
        if p.is_absolute() and p.is_file() and (cfg.allow_local_paths or p.resolve().is_relative_to(cfg.output_dir.resolve())):
            return str(p)
        raise _not_uploaded(ref)
    try:
        data = base64.b64decode(ref, validate=True)
    except binascii.Error as e:
        raise ValueError("image must be the URL of an earlier result or of an upload, an http(s) URL, a data: URI or "
                         f"base64. To use a local file, upload it first: {_upload_command()}") from e
    path = inputs / f"{name}{_guess_ext(data)}"
    path.write_bytes(data)
    return str(path)


def _guess_ext(data: bytes) -> str:
    if data.startswith(b"\x89PNG"):
        return ".png"
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    if data[4:12] in (b"ftypheic", b"ftypheix", b"ftypmif1"):
        return ".heic"
    return ".png"


def _lora_params(given: list[dict[str, Any] | str] | None, m: catalog.Model) -> list[dict[str, Any]]:
    """The engine's `loras` for a request: each stored LoRA's path and strength."""
    if not given:
        return []
    if not m.takes_loras:
        able = ", ".join(x.id for x in catalog.CATALOG if x.takes_loras and models.is_installed(x)) or "none downloaded"
        raise ValueError(f"{m.id} does not take LoRAs (models that do: {able})")
    specs = []
    for item in given:
        if isinstance(item, str):
            item = {"name": item}
        ref = item.get("name") or item.get("file") or item.get("path")
        if not ref:
            raise ValueError('each LoRA needs a "name" (see list_loras)')
        scale = float(item.get("scale", item.get("strength", item.get("weight", 1.0))))
        if not -4 <= scale <= 4:
            raise ValueError("a LoRA's scale is usually 0.5-1 (at most 4)")
        p = Path(str(ref)).expanduser()
        if p.is_absolute() and cfg.allow_local_paths and p.is_file():
            path = p
        else:
            path = lora_store.find(str(ref))
        specs.append({"path": str(path), "scale": scale})
    return specs


def _model_spec(m: catalog.Model) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "family": m.family, "path": str(models.model_path(m)), "name": m.repo,
        "variant": m.variant or "", "low_ram": _low_memory(),
    }
    for c in m.companions:
        if c.role == "text_encoder":
            spec["text_encoder_path"] = str(models.companion_path(m, c))
        else:
            spec.setdefault("companion_paths", {})[c.role] = str(models.companion_path(m, c))
    if m.quantize:
        spec["quantize"] = m.quantize
    return spec


def _submit(m: catalog.Model, kind: str, params: dict[str, Any], output: Path | None = None) -> Job:
    job_id = os.urandom(16).hex()
    params["output"] = str(output or cfg.output_dir / f"{time.strftime('%Y%m%d-%H%M%S')}-{job_id}.{EXT[m.media]}")
    params.setdefault("prompt", "")
    params.setdefault("width", 0)
    params.setdefault("height", 0)
    params.setdefault("guidance", 1.0)
    if params.get("seed") is None:
        params["seed"] = random.randint(0, 2**31 - 1)
    return engine.submit(model_id=m.id, kind=kind, model=_model_spec(m), params=params, job_id=job_id)


PREVIEW_SIDE = 1024  # longest side of an inline preview: a JPEG of 100-250 KB, well under clients' 1 MB limit


# What this server names the files it writes: results ("20261208-131742-<job id>.png", and the engine's
# ".preview" files beside them), uploads ("upload-20261208-…"), fetched inputs and previews (same stems).
# Cleanup deletes only these, so nothing else kept in the outputs folder is touched.
OWN_FILE = re.compile(r"(?:upload-)?\d{8}-\d{6}-[0-9a-f]+\..+")


def _expired(folder: Path, max_age: float, now: float, keep: set[Path]) -> list[Path]:
    """The server's own files directly in `folder` last modified more than `max_age` seconds ago."""
    found = []
    with contextlib.suppress(FileNotFoundError):
        for entry in os.scandir(folder):
            if (entry.is_file(follow_symlinks=False) and OWN_FILE.fullmatch(entry.name)
                    and now - entry.stat(follow_symlinks=False).st_mtime > max_age and Path(entry.path) not in keep):
                found.append(Path(entry.path))
    return found


def clean_outputs(now: float | None = None) -> int:
    """Deletes expired results, uploads and inputs (after `keep_days`) and previews (after `preview_keep_minutes`),
    except the files a queued or running job reads or writes. Returns how many it deleted."""
    now = time.time() if now is None else now
    keep = {Path(v) for j in list(engine.jobs.values()) if j.status not in TERMINAL
            for v in [j.params.get("output"), j.params.get("image"), *(j.params.get("images") or []),
                      *(p.get("path") for p in (j.params.get("train") or {}).get("images", []))] if isinstance(v, str)}
    doomed: list[Path] = []
    if cfg.keep_days > 0:
        for folder in (cfg.output_dir, cfg.output_dir / "inputs"):
            doomed += _expired(folder, cfg.keep_days * 86400, now, keep)
    if cfg.preview_keep_minutes > 0:
        doomed += _expired(cfg.output_dir / "previews", cfg.preview_keep_minutes * 60, now, keep)
    deleted = 0
    for path in doomed:
        with contextlib.suppress(FileNotFoundError):
            path.unlink()
            deleted += 1
    if deleted:
        log.info("cleanup: deleted %d expired file(s) from %s", deleted, cfg.output_dir)
    return deleted


def _cleanup_loop() -> None:
    while True:
        try:
            clean_outputs()
        except Exception:  # noqa: BLE001
            log.exception("cleanup")
        time.sleep(600)


def _preview_jpeg(src: Path) -> bytes | None:
    """A small JPEG of a result (made once with sips, kept in outputs/previews) for include_image."""
    out = cfg.output_dir / "previews" / f"{src.stem}.jpg"
    if not out.is_file():
        out.parent.mkdir(exist_ok=True)
        done = subprocess.run(["/usr/bin/sips", "-Z", str(PREVIEW_SIDE), "-s", "format", "jpeg", "-s", "formatOptions", "82",
                               str(src), "--out", str(out)], capture_output=True)
        if done.returncode != 0 or not out.is_file():
            return None
    return out.read_bytes()


def _job_result(job: Job, details: bool = False, include_image: bool = False) -> CallToolResult:
    """A finished job answers with its link alone; `details` adds the seed, size, timings and peak memory, as
    text (no inline picture: a full-size PNG exceeds the 1 MB message limit of standard MCP clients). Running,
    failed and cancelled jobs answer with their short status."""
    if job.kind == "train" and job.status == "done" and job.result:
        return _trained_result(job)
    if job.status == "done" and job.result and not details:
        content: list[Any] = [TextContent(type="text", text=_file_url(job.result["path"]))]
        content += _preview_content(job) if include_image else []
        return CallToolResult(content=content)
    info = job.summary()
    content: list[Any] = []
    if job.status == "done" and job.result:
        r = job.result
        info["seed"] = r.get("seed", job.params.get("seed"))
        info["url"] = _file_url(r["path"])
        info["file"] = Path(r["path"]).name
        for key in ("width", "height", "size", "frames", "duration", "sample_rate", "gaussians", "faces", "vertices", "seconds",
                    "peak_memory"):
            if key in r:
                info[key] = r[key]
        if r.get("poster"):
            info["poster_url"] = _file_url(r["poster"])
    elif job.status not in TERMINAL:
        info["queue_position"] = engine.queue_position(job)
        info["next"] = (f"Still running. Call get_job(job_id={job.id!r}); it waits up to 10 minutes by itself, "
                        "so do not sleep or poll quickly.")
    content.insert(0, TextContent(type="text", text=json.dumps(info, indent=1)))
    if include_image and job.status == "done":
        content += _preview_content(job)
    return CallToolResult(content=content, is_error=job.status == "failed")


def _trained_result(job: Job) -> CallToolResult:
    """A finished training: the new LoRA's name and how to use it."""
    r = job.result or {}
    train = job.params.get("train") or {}
    name = Path(r.get("path", "")).stem
    trigger = train.get("trigger")
    info = {
        "lora": name, "status": "trained", "layers": r.get("layers"), "steps": r.get("steps"), "final_loss": r.get("loss"),
        "minutes": round((r.get("seconds") or 0) / 60, 1), "pictures": len(train.get("images", [])),
        "trigger": trigger,
        "next": (f'Use it with model {job.model_id!r} (or another SDXL model of the same kind): loras=[{{"name": "{name}", '
                 f'"scale": 0.8}}]' + (f', with "{trigger}" in the prompt.' if trigger else ".")),
    }
    return CallToolResult(content=[TextContent(type="text", text=json.dumps(info, indent=1))])


def _preview_content(job: Job) -> list[Any]:
    """The inline preview of a finished image job (a video's first frame); nothing for sound or 3D."""
    r = job.result or {}
    image = r.get("path") if str(r.get("path", "")).endswith(".png") else r.get("poster")
    data = _preview_jpeg(Path(image)) if image and Path(image).is_file() else None
    if data is None:
        return []
    return [ImageContent(type="image", mime_type="image/jpeg", data=base64.b64encode(data).decode())]


async def _run(job: Job, ctx: Context | None, wait_seconds: float | None, details: bool = False,
               include_image: bool = False) -> CallToolResult:
    last = [0.0]

    async def report(j: Job) -> None:
        if ctx is None or time.monotonic() - last[0] < 2:
            return
        last[0] = time.monotonic()
        msg = j.phase or j.status
        with contextlib.suppress(Exception):
            if j.step is not None and j.total:
                await ctx.report_progress(j.step, j.total, msg)
            else:
                await ctx.report_progress(0, None, msg)

    await engine.wait(job, cfg.default_wait if wait_seconds is None else wait_seconds, report)
    return await asyncio.to_thread(_job_result, job, details, include_image)


def _error(message: str) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=message)], is_error=True)


WaitArg = Annotated[float | None, Field(description="Seconds to wait for the result before returning a job_id to poll "
                                                    "(default 600; 0 returns at once).", ge=0, le=3600)]
IncludeImageArg = Annotated[bool, Field(description="Also return a small preview of the result inline (a JPEG, at most "
                                                   f"{PREVIEW_SIDE} px; a video's first frame). Default: the link only.")]
SeedArg = Annotated[int | None, Field(description="Random seed; omit for a random one.", ge=0)]
LoraArg = Annotated[list[dict[str, Any] | str] | None, Field(description=(
    'LoRAs to apply, e.g. [{"name": "my-style", "scale": 0.8}] (scale 1 = as trained; 0.5-1 is usual). '
    "Names come from list_loras; a LoRA must be trained for the model's family (see list_loras' trained_for). "
    "Get one onto the server with ./upload.sh file.safetensors or download_lora."))]
ImageRef = Annotated[str, Field(description="Usually the URL (or file name) of an earlier result or upload from this server, used in place: never download and re-upload it. Also any http(s) URL, a data: URI or base64.")]


# ---------------------------------------------------------------- tools: models

@mcp.tool()
async def list_models(media: Annotated[Literal["image", "video", "audio", "3d", "tagger"] | None,
                                       Field(description="Only models making this.")] = None) -> CallToolResult:
    """Lists the models this server can run, whether each is downloaded, and its default settings."""
    with contextlib.suppress(Exception):
        await engine.ensure_ready()
    rows = []
    for m in catalog.CATALOG:
        if media and m.media != media:
            continue
        d = downloader.downloads.get(m.id)
        rows.append({
            "id": m.id, "name": m.name, "media": m.media, "family": m.family, "detail": m.detail,
            "downloaded": models.is_installed(m),
            "download": d.summary() if d and d.status == "running" else None,
            "download_size_gb": m.size_gb, "recommended_ram_gb": m.memory_gb, "license": m.license,
            "default_steps": m.default_steps(), "step_range": m.step_range(),
            "default_guidance": m.default_guidance() if m.supports_guidance else None,
            "negative_prompt": m.supports_negative_prompt, "reference_images": m.takes_reference_image,
            **({"default_negative_prompt": m.default_negative} if m.default_negative else {}),
            "loras": m.takes_loras, "trains_loras": m.trains_loras, "transparent_background": m.produces_alpha,
        })
    host = engine.info or {}
    text = json.dumps({"device": host.get("device"), "memory_gb": round(host.get("memory", 0) / 2**30) or None,
                       "upload_local_picture": _upload_command(),
                       "models": rows}, indent=1)
    return CallToolResult(content=[TextContent(type="text", text=text)])


@mcp.tool()
async def download_model(
    model_id: Annotated[str, Field(description="A model id from list_models.")],
    ctx: Context,
    confirm: Annotated[bool, Field(description="Set true only after the user has explicitly agreed to this download "
                                               "and its size. Without it, nothing is downloaded.")] = False,
    include_quality: Annotated[bool, Field(description="LTX video only: also fetch the dev transformer needed by "
                                                       "quality=true (about 11-20 GB more).")] = False,
    wait_seconds: WaitArg = None,
) -> CallToolResult:
    """Downloads a model from Hugging Face (3-38 GB). Ask the user first, then call with confirm=true. The call waits
    up to wait_seconds (default 600) while the download runs, reporting progress; if it is not finished by then,
    call get_download, which waits again. Do not poll in a loop or sleep between calls."""
    try:
        m = catalog.find(model_id)
    except KeyError as e:
        return _error(str(e))
    if models.is_installed(m, include_quality):
        return CallToolResult(content=[TextContent(type="text", text=f"{m.id} is already downloaded.")])
    running = downloader.downloads.get(m.id)
    if not confirm and not (running and running.status == "running"):
        size = m.size_gb + (15 if include_quality else 0)
        return CallToolResult(content=[TextContent(type="text", text=json.dumps({
            "model": m.id, "status": "not started", "download_size_gb": round(size, 1),
            "recommended_ram_gb": m.memory_gb,
            "next": f"Ask the user whether to download {m.name} (about {size:.0f} GB). "
                    "Only if they agree, call download_model again with confirm=true.",
        }))])
    d = downloader.start(m, include_quality)
    return await _wait_download(d, ctx, wait_seconds)


async def _wait_download(d: models.Download, ctx: Context | None, wait_seconds: float | None) -> CallToolResult:
    async def tick(dl: models.Download) -> None:
        info = dl.summary()  # also records a speed sample
        if ctx is None:
            return
        have, total = dl.downloaded_bytes(), dl.total_bytes
        detail = ", ".join(str(info[k]) for k in ("progress", "speed") if k in info)
        if "eta_minutes" in info:
            detail += f", about {info['eta_minutes']:.0f} min left"
        with contextlib.suppress(Exception):
            await ctx.report_progress(min(have, total) / 1e9 if total else have / 1e9, total / 1e9 if total else None,
                                      f"Downloading {dl.model_id}: {detail or dl.step}")

    await downloader.wait(d, cfg.default_wait if wait_seconds is None else wait_seconds, tick)
    info = d.summary()
    if d.status == "running":
        info["next"] = (f"Still downloading. Tell the user the progress, then call get_download(model_id={d.model_id!r}); "
                        "it waits up to 10 minutes by itself, so do not sleep or poll quickly.")
    elif d.status == "done":
        info["next"] = "Ready: the model can be used now."
    return CallToolResult(content=[TextContent(type="text", text=json.dumps(info, indent=1))],
                          is_error=d.status == "failed")


@mcp.tool()
async def get_download(
    ctx: Context,
    model_id: Annotated[str | None, Field(description="The model being downloaded; omit to list every download.")] = None,
    wait_seconds: WaitArg = None,
) -> CallToolResult:
    """Waits for a model download to finish (up to wait_seconds, default 600) while reporting progress, then returns
    its status: progress in GB and percent, speed and ETA. Without model_id, lists all downloads at once."""
    if model_id is None:
        running = [d for d in downloader.downloads.values() if d.status == "running"]
        if len(running) != 1:
            rows = [d.summary() for d in downloader.downloads.values()]
            return CallToolResult(content=[TextContent(type="text", text=json.dumps(rows or "no downloads", indent=1))])
        d = running[0]
    else:
        try:
            m = catalog.find(model_id)
        except KeyError as e:
            return _error(str(e))
        d = downloader.downloads.get(m.id)
        if d is None:
            state = "already downloaded" if models.is_installed(m) else "not downloading"
            return CallToolResult(content=[TextContent(type="text", text=f"{m.id}: {state}")])
    return await _wait_download(d, ctx, wait_seconds)


@mcp.tool()
async def cancel_download(model_id: Annotated[str, Field(description="The model being downloaded.")]) -> CallToolResult:
    """Stops a model download. Files already finished are kept; the file in progress is discarded, so a later
    download_model starts that file over."""
    try:
        m = catalog.find(model_id)
    except KeyError as e:
        return _error(str(e))
    d = await downloader.cancel(m.id)
    if d is None:
        return _error(f"{m.id} is not being downloaded")
    return CallToolResult(content=[TextContent(type="text", text=json.dumps(d.summary(), indent=1))])


# ---------------------------------------------------------------- tools: generation

@mcp.tool()
async def generate_image(
    prompt: Annotated[str, Field(description="What to draw. For edit models, what to change in the reference image(s).")],
    ctx: Context,
    model: Annotated[str | None, Field(description="Model id from list_models; default: the first downloaded image model.")] = None,
    width: Annotated[int, Field(ge=256, le=4096)] = 1024,
    height: Annotated[int, Field(ge=256, le=4096)] = 1024,
    steps: Annotated[int | None, Field(description="Default: the model's own.")] = None,
    guidance: Annotated[float | None, Field(description="CFG scale, for models that take it.", ge=1, le=10)] = None,
    negative_prompt: Annotated[str | None, Field(description="For models that take one.")] = None,
    reference_images: Annotated[list[str] | None, Field(description="Pictures to edit / take from (FLUX.2 Klein, FLUX 3, "
                                                                    "Qwen-Image Edit, SenseNova): the URL (or file name) of an earlier result or upload from this server, used in place: never download and re-upload it; or other URLs.")] = None,
    transparent_background: Annotated[bool, Field(description="Ming-Image only: keep the alpha channel.")] = False,
    loras: LoraArg = None,
    seed: SeedArg = None,
    wait_seconds: WaitArg = None,
    include_image: IncludeImageArg = False,
) -> CallToolResult:
    """Generates an image from a prompt (or edits reference images); returns the PNG's link."""
    try:
        m = _resolve_model(model, catalog.IMAGE, edits=bool(reference_images))
        if m.is_upscaler:
            raise ValueError("use upscale_image for SeedVR2")
        _require_installed(m)
        params: dict[str, Any] = {
            "prompt": prompt, "seed": seed, "steps": _check_steps(m, steps),
            "width": _snap(width, m.size_multiple), "height": _snap(height, m.size_multiple),
            "guidance": guidance if guidance is not None and m.supports_guidance else m.default_guidance(),
            "flatten_alpha": not (transparent_background and m.produces_alpha),
        }
        negative_prompt = negative_prompt or m.default_negative
        if negative_prompt and m.supports_negative_prompt:
            params["negative_prompt"] = negative_prompt
        if reference_images:
            if not m.takes_reference_image:
                raise ValueError(f"{m.id} does not take reference images")
            params["images"] = [_input_image(r) for r in reference_images]
        elif m.requires_reference_image:
            raise ValueError(f"{m.id} needs reference_images")
        if loras:
            params["loras"] = _lora_params(loras, m)
    except (ValueError, KeyError, OSError) as e:
        return _error(str(e))
    return await _run(_submit(m, "image", params), ctx, wait_seconds, include_image=include_image)


@mcp.tool()
async def edit_image(
    image: Annotated[str, Field(description="The picture to edit: the URL (or file name) of an earlier result or upload from this server, used in place: never download and re-upload it. Also any http(s) URL.")],
    instruction: Annotated[str, Field(description="What to change, e.g. 'make both people blond'. The rest is kept.")],
    ctx: Context,
    model: Annotated[str | None, Field(description="Default: the first downloaded model that edits (flux2-klein-4b, "
                                                   "flux3-klein, qwen-image-edit-2511, sensenova-u1.5).")] = None,
    width: Annotated[int | None, Field(ge=256, le=4096, description="Default 1024.")] = None,
    height: Annotated[int | None, Field(ge=256, le=4096, description="Default 1024.")] = None,
    extra_images: Annotated[list[str] | None, Field(description="More reference pictures, for models that read several.")] = None,
    steps: Annotated[int | None, Field(description="Default: the model's own.")] = None,
    loras: LoraArg = None,
    seed: SeedArg = None,
    wait_seconds: WaitArg = None,
    include_image: IncludeImageArg = False,
) -> CallToolResult:
    """Edits a picture as the instruction says (change colours, hair, clothes, background, add or remove things)
    and returns the new PNG's link. A local file or a picture pasted into the chat cannot be sent directly: upload the file
    with ./upload.sh (see `upload_local_picture` in list_models), then pass the link it prints; use the width x height
    it prints to keep the aspect ratio. Don't send base64."""
    return await generate_image(
        prompt=instruction, ctx=ctx, model=model, width=width or 1024, height=height or 1024, steps=steps,
        reference_images=[image] + (extra_images or []), loras=loras, seed=seed, wait_seconds=wait_seconds,
        include_image=include_image,
    )


@mcp.tool()
async def generate_video(
    prompt: Annotated[str, Field(description="The clip, its motion and its sound.")],
    ctx: Context,
    model: Annotated[str | None, Field(description="ltx-2.3-q4, ltx-2.3-q8, ltx-2.5-q4 (with sound) or wan2.2-i2v-a14b (animates "
                                                   "first_frame, 16 fps, no sound); default: the first downloaded.")] = None,
    width: Annotated[int, Field(ge=256, le=2048, description="Snapped to a multiple of 64 (Wan 2.2: of 16).")] = 768,
    height: Annotated[int, Field(ge=256, le=2048, description="Snapped to a multiple of 64 (Wan 2.2: of 16).")] = 512,
    seconds: Annotated[float, Field(ge=1, le=10, description="Wan 2.2: at most 7.5 s.")] = 5.0,
    fps: Annotated[Literal[16, 24, 25, 30], Field(description="LTX: 24, 25 or 30. Wan 2.2 always makes 16.")] = 24,
    first_frame: Annotated[str | None, Field(description="Image the clip starts from: the URL (or file name) of an earlier result or upload from this server, used in place: never download and re-upload it; or another URL.")] = None,
    last_frame: Annotated[str | None, Field(description="Image the clip ends on (same forms as first_frame).")] = None,
    quality: Annotated[bool, Field(description="Full guided pipeline: slower, better (needs include_quality download).")] = False,
    auto_duration: Annotated[bool, Field(description="LTX-2.5 only: let the model pick the length, up to `seconds`.")] = False,
    sampler: Annotated[Literal["unipc", "euler"] | None, Field(description="Wan 2.2 only: unipc (default) or euler, for "
                                                                         "few-step LoRAs such as lightx2v's (with steps=4, guidance=1).")] = None,
    steps: Annotated[int | None, Field(description="LTX: first-stage steps, default 8 (30 with quality). Wan 2.2: default 40.")] = None,
    guidance: Annotated[float | None, Field(description="LTX with quality: video CFG (default 3). Wan 2.2: CFG (default 3.5).")] = None,
    negative_prompt: Annotated[str | None, Field(description="LTX with quality, and Wan 2.2.")] = None,
    loras: LoraArg = None,
    seed: SeedArg = None,
    wait_seconds: WaitArg = None,
    include_image: IncludeImageArg = False,
) -> CallToolResult:
    """Generates a video clip (MP4, H.264) with LTX-2 (with sound) or Wan 2.2 (from a first frame, silent); returns its
    link."""
    try:
        m = _resolve_model(model, catalog.VIDEO)
        _require_installed(m, quality)
        if m.is_wan:
            # Wan 2.2: 16 fps, 4k + 1 frames (5 to 121), sides multiples of 16 within 1280 x 704 pixels, a first frame.
            if not first_frame:
                raise ValueError(f"{m.id} animates a picture: pass first_frame")
            if quality or auto_duration:
                raise ValueError(f"{m.id} has no quality or auto_duration mode")
            w, h = _snap(width, 16), _snap(height, 16)
            if w * h > 1280 * 704:
                raise ValueError(f"{m.id} makes at most 1280 x 704 pixels (921,600); {w} x {h} is more")
            params: dict[str, Any] = {
                "prompt": prompt, "seed": seed, "steps": _check_steps(m, steps),
                "width": w, "height": h, "frames": min(121, int(round(seconds * 16 / 4)) * 4 + 1), "fps": 16.0,
                "guidance": guidance if guidance is not None else m.default_guidance(),
                "negative_prompt": negative_prompt or m.default_negative,
            }
            if sampler:
                params["sampler"] = sampler
        else:
            if fps == 16:
                raise ValueError(f"{m.id} makes 24, 25 or 30 fps")
            if sampler:
                raise ValueError(f"{m.id} has no sampler choice (Wan 2.2 only)")
            params = {
                "prompt": prompt, "seed": seed, "steps": _check_steps(m, steps, quality),
                "width": _snap(width, 64), "height": _snap(height, 64),
                "frames": int(round(seconds * fps / 8)) * 8 + 1, "fps": float(fps),
                "guidance": guidance if quality and guidance is not None else m.default_guidance(quality),
            }
            if quality:
                params["quality"] = True
                if negative_prompt:
                    params["negative_prompt"] = negative_prompt
            if auto_duration and m.family == "ltx-2.5":
                params["auto_duration"] = True
        if first_frame:
            params["image"] = _input_image(first_frame)
        if last_frame:
            params["last_image"] = _input_image(last_frame)
        if loras:
            params["loras"] = _lora_params(loras, m)
    except (ValueError, KeyError, OSError) as e:
        return _error(str(e))
    return await _run(_submit(m, "video", params), ctx, wait_seconds, include_image=include_image)


@mcp.tool()
async def generate_song(
    prompt: Annotated[str, Field(description="The music: genre, mood, instruments, voice.")],
    ctx: Context,
    lyrics: Annotated[str | None, Field(description="Lyrics with section tags on their own lines ([verse], [chorus], ...). "
                                                    "Omit for an instrumental.")] = None,
    duration: Annotated[float, Field(ge=10, le=360, description="Longest the song may last, in seconds.")] = 60,
    model: Annotated[str | None, Field(description="minimax-music3-4bit or minimax-music3-8bit.")] = None,
    steps: Annotated[int | None, Field(description="Flow steps per window, 8-30 (default 30).")] = None,
    seed: SeedArg = None,
    wait_seconds: WaitArg = None,
) -> CallToolResult:
    """Composes a song with vocals (or an instrumental) with MiniMax-Music3; returns the WAV's link."""
    try:
        m = _resolve_model(model, catalog.AUDIO, family="minimax-music3")
        if m.family != "minimax-music3":
            raise ValueError("generate_song takes a MiniMax-Music3 model")
        _require_installed(m)
        params = {"prompt": prompt, "lyrics": lyrics.strip() if lyrics and lyrics.strip() else "[instrumental]",
                  "duration": float(duration), "steps": _check_steps(m, steps), "seed": seed}
    except (ValueError, KeyError) as e:
        return _error(str(e))
    return await _run(_submit(m, "song", params), ctx, wait_seconds)


@mcp.tool()
async def generate_sound_effect(
    prompt: Annotated[str, Field(description="The sound: footsteps on gravel, rain on a tin roof, ... (no music or speech).")],
    ctx: Context,
    duration: Annotated[float, Field(ge=0.5, le=30)] = 5.0,
    steps: Annotated[int | None, Field(description="10-200 (default 100).")] = None,
    guidance: Annotated[float | None, Field(ge=1, le=10, description="Default 4.")] = None,
    negative_prompt: str | None = None,
    seed: SeedArg = None,
    wait_seconds: WaitArg = None,
) -> CallToolResult:
    """Makes a sound effect or ambience (48 kHz mono WAV) with MOSS-SoundEffect; returns its link."""
    try:
        m = catalog.find("moss-soundeffect")
        _require_installed(m)
        params = {"prompt": prompt, "duration": round(duration, 1), "steps": _check_steps(m, steps),
                  "guidance": guidance or m.default_guidance(), "seed": seed}
        if negative_prompt:
            params["negative_prompt"] = negative_prompt
    except (ValueError, KeyError) as e:
        return _error(str(e))
    return await _run(_submit(m, "sound", params), ctx, wait_seconds)


@mcp.tool()
async def upscale_image(
    image: ImageRef,
    ctx: Context,
    factor: Annotated[float, Field(ge=1.5, le=4, description="How much the sides grow (2-4 recommended).")] = 2.0,
    softness: Annotated[float, Field(ge=0, le=1, description="Softening before enlarging, for noisy pictures.")] = 0.0,
    seed: SeedArg = None,
    wait_seconds: WaitArg = None,
    include_image: IncludeImageArg = False,
) -> CallToolResult:
    """Enlarges a picture with SeedVR2 3B (one-step diffusion upscaler); returns the PNG's link."""
    try:
        m = catalog.find("seedvr2-3b")
        _require_installed(m)
        params = {"images": [_input_image(image)], "upscale": factor, "softness": softness, "steps": 1, "seed": seed}
    except (ValueError, KeyError, OSError) as e:
        return _error(str(e))
    return await _run(_submit(m, "upscale", params), ctx, wait_seconds, include_image=include_image)


@mcp.tool()
async def image_to_3d(
    image: ImageRef,
    ctx: Context,
    model: Annotated[Literal["trellis2", "idol"] | None, Field(
        description="trellis2: a textured mesh (PBR textures, ~200k faces), about 3 minutes; idol: Gaussian splats "
                    "drawn as discs, faster. Default: trellis2 when downloaded, else idol.")] = None,
    kind: Annotated[Literal["synthetic", "real"], Field(description="Idol only. synthetic: a render or generated "
                                                                    "picture cropped tight; real: a photo.")] = "synthetic",
    gaussians: Annotated[int, Field(ge=32768, le=1048576, description="Idol only: detail; a multiple of 32.")] = 262144,
    resolution: Annotated[Literal["512", "1024", "1024_cascade", "1536_cascade"], Field(
        description="TRELLIS.2 only: the voxel resolution. 1024_cascade (default) is the reference's; 512 is "
                    "faster and coarser.")] = "1024_cascade",
    faces: Annotated[int, Field(ge=10000, le=2000000, description="TRELLIS.2 only: the most faces the GLB keeps.")] = 200000,
    texture_size: Annotated[Literal[1024, 2048, 4096], Field(description="TRELLIS.2 only: the textures' side.")] = 2048,
    steps: Annotated[int | None, Field(ge=4, le=100, description="Default 12 (TRELLIS.2, 4-50) or 50 (Idol, 10-100).")] = None,
    guidance: Annotated[float | None, Field(ge=1, le=10, description="Default 7.5 (TRELLIS.2) or 3 (Idol).")] = None,
    seed: SeedArg = None,
    wait_seconds: WaitArg = None,
) -> CallToolResult:
    """Turns one picture of one object into a 3D object (GLB): a textured mesh with TRELLIS.2, or Gaussian splats
    with Idol; returns its link. The object is cut out of its background automatically (or by the picture's alpha)."""
    try:
        if model is None:
            model = "trellis2" if models.is_installed(catalog.find("trellis2")) else "idol"
        m = catalog.find(model)
        _require_installed(m)
        lo, hi = m.step_range()
        steps = steps if steps is not None else m.default_steps()
        if not lo <= steps <= hi:
            raise ValueError(f"{m.name} takes {lo} to {hi} steps")
        params: dict[str, Any] = {"image": _input_image(image), "steps": steps, "seed": seed,
                                  "guidance": guidance if guidance is not None else m.default_guidance()}
        if m.family == "trellis2":
            params.update({"mode": resolution, "faces": faces, "texture_size": texture_size})
        else:
            params.update({"mode": kind, "num_gaussians": gaussians - gaussians % 32})
    except (ValueError, KeyError, OSError) as e:
        return _error(str(e))
    return await _run(_submit(m, "3d", params), ctx, wait_seconds)


# ---------------------------------------------------------------- tools: LoRAs

@mcp.tool()
async def list_loras() -> CallToolResult:
    """The LoRA files on the server: name (to pass in a generation's `loras`), size, what each was trained for
    (sdxl, flux, ...: use it with a model of that family) and, when its trainer recorded them, its most frequent
    training tags, which usually include its trigger words."""
    rows = await asyncio.to_thread(lora_store.all_loras)
    able = [m.id for m in catalog.CATALOG if m.takes_loras and models.is_installed(m)]
    text = json.dumps({"loras": rows, "models_taking_loras": able,
                       "add_one": "./upload.sh file.safetensors (from your machine), or download_lora(url)"}, indent=1)
    return CallToolResult(content=[TextContent(type="text", text=text)])


@mcp.tool()
async def download_lora(
    url: Annotated[str, Field(description="A direct link to the .safetensors: a Hugging Face file link (…/blob/… or "
                                          "…/resolve/…, or 'user/repo/file.safetensors'), a Civitai download link "
                                          "(civitai.com/api/download/models/<version id>, or a model page URL with "
                                          "?modelVersionId=…), or any other https link.")],
    ctx: Context,
    name: Annotated[str | None, Field(description="Name to store it under; default: the file's own name.")] = None,
    overwrite: Annotated[bool, Field(description="Replace a different LoRA stored under the same name.")] = False,
) -> CallToolResult:
    """Fetches a LoRA (.safetensors, usually 20-900 MB) onto the server, where generations can use it by name.
    Checks it is a LoRA and returns its name and what it was trained for. Some Civitai files need the server's
    CIVITAI_TOKEN."""
    d = lora_store.Download(url, name, overwrite)
    local = Path(url).expanduser()
    if local.is_absolute() and cfg.allow_local_paths and local.is_file():
        worker = asyncio.create_task(asyncio.to_thread(d.copy_from, local))
    else:
        worker = asyncio.create_task(asyncio.to_thread(d.run))
    while not worker.done():
        await asyncio.wait({worker}, timeout=2)
        with contextlib.suppress(Exception):
            total = d.total / 2**20 if d.total else None
            await ctx.report_progress(d.done / 2**20, total, f"Downloading LoRA: {d.done / 2**20:.0f} MB")
    if d.error:
        return _error(d.error)
    return CallToolResult(content=[TextContent(type="text", text=json.dumps(d.result, indent=1))])


def _tagger() -> tagger.Tagger:
    m = catalog.find("wd-tagger")
    if not models.is_installed(m):
        raise ValueError(f"the picture tagger ({m.id}, about {m.size_gb:.1f} GB) is not downloaded: ask the user, then "
                         f"download_model(model_id={m.id!r}, confirm=true). Or give every picture its own caption.")
    return tagger.get(models.model_path(m))


def _caption(base: str, trigger: str | None) -> str:
    """A caption with the trigger word first (added when it is not there)."""
    base = base.strip()
    if trigger and not re.match(rf"\s*{re.escape(trigger)}\s*(,|$)", base):
        return f"{trigger}, {base}" if base else trigger
    return base


@mcp.tool()
async def tag_images(
    images: Annotated[list[str], Field(description="Pictures: links or file names of uploads / results on this server.")],
    trigger: Annotated[str | None, Field(description="Trigger word to put first in each caption.")] = None,
    threshold: Annotated[float, Field(ge=0.1, le=0.95, description="Lowest confidence for a tag (0.35 is usual).")] = 0.35,
    exclude_tags: Annotated[list[str] | None, Field(description="Tags to leave out (e.g. the fixed features of a character "
                                                               "the trigger word should carry: hair colour, eye colour).")] = None,
) -> CallToolResult:
    """Danbooru-style tags for pictures (WD tagger), as captions for train_lora: run it first to see and edit what
    train_lora would use. Returns, for each picture, its caption (trigger first, then the tags, most confident
    first) and rating."""
    try:
        paths = [_input_image(r) for r in images]
        t = await asyncio.to_thread(_tagger)
        exclude = {x.strip().replace("_", " ") for x in exclude_tags or []}
        rows = []
        for path in paths:
            tags = await asyncio.to_thread(t.tag, path, threshold)
            rows.append({"image": Path(path).name, "caption": tags.caption(trigger, exclude), "rating": tags.rating})
    except (ValueError, OSError) as e:
        return _error(str(e))
    return CallToolResult(content=[TextContent(type="text", text=json.dumps(rows, indent=1, ensure_ascii=False))])


@mcp.tool()
async def train_lora(
    name: Annotated[str, Field(description="The new LoRA's name (letters, digits, - and _).")],
    images: Annotated[list[str | dict[str, str]], Field(description=(
        'Training pictures (10-40 is typical; at least 1): links or file names of uploads / results, or '
        '{"image": ..., "caption": "..."} to give a caption. Pictures without one are auto-tagged (wd-tagger).'))],
    ctx: Context,
    trigger: Annotated[str | None, Field(description="A rare word that will call up what is learnt, e.g. 'zk_mira'; "
                                                     "put first in every caption. Default: the name.")] = None,
    model: Annotated[str | None, Field(description="An SDXL model (trains_loras=true in list_models); default: the first "
                                                   "downloaded.")] = None,
    steps: Annotated[int | None, Field(ge=50, le=10000, description="Default: 100 per picture, 500-2000.")] = None,
    rank: Annotated[int, Field(ge=2, le=128, description="Capacity: 16 is usual (an ~80 MB file); 8 for a simple style.")] = 16,
    learning_rate: Annotated[float, Field(ge=1e-6, le=1e-3)] = 1e-4,
    resolution: Annotated[int, Field(ge=512, le=1536, description="Training size: 1024 for SDXL; 768 is faster.")] = 1024,
    exclude_tags: Annotated[list[str] | None, Field(description="Tags left out of auto captions: the features the trigger "
                                                               "should carry (a character's hair or eye colour...).")] = None,
    overwrite: Annotated[bool, Field(description="Replace an existing LoRA of this name.")] = False,
    seed: SeedArg = None,
    wait_seconds: WaitArg = None,
) -> CallToolResult:
    """Trains a new LoRA (SDXL) from pictures of a character, object or style, and stores it on the server under
    `name` for use in `loras`. Long (an hour or more for 1000-2000 steps at 1024): the call returns a job_id to follow
    with get_job, whose progress shows the step and the loss. Upload local pictures with ./upload.sh first. Ask the
    user before starting: it occupies the server for that long."""
    try:
        m = _resolve_model(model, catalog.IMAGE, family="sdxl")
        if not m.trains_loras:
            raise ValueError(f"{m.id} cannot train LoRAs; models that can: "
                             + ", ".join(x.id for x in catalog.CATALOG if x.trains_loras))
        _require_installed(m)
        if not 1 <= len(images) <= 200:
            raise ValueError("give 1-200 pictures (10-40 is typical)")
        clean = lora_store.clean_name(name)
        stem = Path(clean).stem
        trigger = (trigger or stem).strip()
        target = lora_store.folder() / clean
        if target.exists() and not overwrite:
            raise ValueError(f"a LoRA named {stem!r} exists: pick another name or pass overwrite=true")
        if any(j.kind == "train" and j.status not in TERMINAL and j.params.get("output") == str(target)
               for j in engine.jobs.values()):
            raise ValueError(f"a LoRA named {stem!r} is already being trained")
        exclude = {x.strip().replace("_", " ") for x in exclude_tags or []}
        pictures = []
        t = None
        for item in images:
            if isinstance(item, dict):
                ref, caption = item.get("image") or item.get("url") or "", item.get("caption")
            else:
                ref, caption = item, None
            path = _input_image(ref)
            if not caption:
                t = t or await asyncio.to_thread(_tagger)
                caption = (await asyncio.to_thread(t.tag, path)).caption(trigger, exclude)
            pictures.append({"path": path, "caption": _caption(caption, trigger)})
        steps = steps or max(500, min(2000, 100 * len(pictures)))
        params: dict[str, Any] = {
            "seed": seed, "steps": steps, "prompt": f"LoRA {stem}",
            "train": {"images": pictures, "rank": rank, "alpha": rank / 2, "learning_rate": learning_rate,
                      "resolution": resolution - resolution % 64, "trigger": trigger, "name": stem, "base_model": m.repo},
        }
    except (ValueError, KeyError, OSError) as e:
        return _error(str(e))
    job = _submit(m, "train", params, output=target)
    return await _run(job, ctx, wait_seconds)


@mcp.tool()
async def delete_lora(name: Annotated[str, Field(description="The LoRA's name, from list_loras.")]) -> CallToolResult:
    """Deletes a LoRA file from the server. Ask the user first."""
    try:
        gone = lora_store.delete(name)
    except ValueError as e:
        return _error(str(e))
    return CallToolResult(content=[TextContent(type="text", text=f"deleted {gone}")])


# ---------------------------------------------------------------- tools: jobs

@mcp.tool()
async def get_job(
    job_id: str,
    ctx: Context,
    wait_seconds: WaitArg = None,
    include_image: IncludeImageArg = False,
    details: Annotated[bool, Field(description="When done, also return the seed, size, timings and peak memory "
                                               "(text only). Default: the link only.")] = False,
) -> CallToolResult:
    """Status of a generation job; waits for it to finish (up to wait_seconds) and returns its result."""
    job = engine.jobs.get(job_id)
    if job is None:
        return _error(f"no job {job_id}")
    return await _run(job, ctx, wait_seconds, details, include_image)


@mcp.tool()
async def list_jobs() -> CallToolResult:
    """Recent and queued jobs, newest first."""
    rows = [j.summary() for j in sorted(engine.jobs.values(), key=lambda j: j.created, reverse=True)][:50]
    return CallToolResult(content=[TextContent(type="text", text=json.dumps(rows, indent=1))])


@mcp.tool()
async def cancel_job(job_id: str) -> CallToolResult:
    """Cancels a queued or running job."""
    if job_id not in engine.jobs:
        return _error(f"no job {job_id}")
    job = await engine.cancel(job_id)
    return CallToolResult(content=[TextContent(type="text", text=json.dumps(job.summary()))])


@mcp.tool()
async def unload_model() -> CallToolResult:
    """Frees the GPU memory held by the loaded model (when no job is running)."""
    await engine.unload()
    return CallToolResult(content=[TextContent(type="text", text="unloaded")])


# ---------------------------------------------------------------- HTTP routes

@mcp.custom_route("/health", methods=["GET"])
async def health(_request: Request) -> Response:
    return JSONResponse({"ok": True, "engine": engine.info,
                         "running": [j.id for j in engine.jobs.values() if j.status == "running"]})


UPLOAD_TYPES = (".png", ".jpg", ".webp", ".heic")


def _image_size(path: Path) -> tuple[int, int] | None:
    done = subprocess.run(["/usr/bin/sips", "-g", "pixelWidth", "-g", "pixelHeight", str(path)],
                          capture_output=True, text=True)
    w, h = (re.search(rf"{k}: (\d+)", done.stdout) for k in ("pixelWidth", "pixelHeight"))
    return (int(w.group(1)), int(h.group(1))) if done.returncode == 0 and w and h else None


def _store_upload(data: bytes) -> dict[str, Any]:
    """Saves an uploaded picture and describes it. The name carries the content's hash, so sending the same
    picture again returns the existing link (its age is reset). Formats the engine can't read (GIF, TIFF, BMP,
    AVIF...) are converted to PNG with sips; anything sips can't read is refused."""
    digest = hashlib.sha256(data).hexdigest()[:32]
    for old in cfg.output_dir.glob(f"upload-*-{digest}.*"):
        if old.suffix in UPLOAD_TYPES and (size := _image_size(old)):
            old.touch()
            return {"url": _file_url(old), "file": old.name, "width": size[0], "height": size[1]}
    stem = f"upload-{time.strftime('%Y%m%d-%H%M%S')}-{digest}"
    ext = _guess_ext(data)
    known = data.startswith(b"\x89PNG") or data[:3] == b"\xff\xd8\xff" or ext in (".webp", ".heic")
    path = cfg.output_dir / f"{stem}{ext if known else '.src'}"
    path.write_bytes(data)
    if not known:
        png = path.with_suffix(".png")
        subprocess.run(["/usr/bin/sips", "-s", "format", "png", str(path), "--out", str(png)], capture_output=True)
        path.unlink()
        path = png
    size = _image_size(path) if path.is_file() else None
    if size is None:
        path.unlink(missing_ok=True)
        raise ValueError("not a picture this server can read (PNG, JPEG, WebP, HEIC, GIF, TIFF, BMP...)")
    return {"url": _file_url(path), "file": path.name, "width": size[0], "height": size[1]}


@mcp.custom_route("/upload", methods=["POST"])
async def upload(request: Request) -> Response:
    """Stores a picture sent as the raw request body (upload.sh, or curl --data-binary @pic.png) and returns
    {"url", "file", "width", "height"}, for use as an input to edit_image, upscale_image, generate_video or
    image_to_3d."""
    data = await request.body()
    if not data:
        return JSONResponse({"error": "send the picture as the request body"}, status_code=400)
    if len(data) > MAX_INPUT_BYTES:
        return JSONResponse({"error": "larger than 64 MB"}, status_code=413)
    try:
        return JSONResponse(await asyncio.to_thread(_store_upload, data))
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=415)


@mcp.custom_route("/loras", methods=["POST"])
async def upload_lora(request: Request) -> Response:
    """Stores a LoRA sent as the raw request body (upload.sh file.safetensors), named by ?name=…; returns its
    description (name, size, trained_for). Streams to disk: LoRAs run to hundreds of MB."""
    name = request.query_params.get("name") or "lora.safetensors"
    overwrite = request.query_params.get("overwrite") in ("1", "true")
    tmp = lora_store.incoming()
    written = 0
    try:
        with open(tmp, "wb") as f:
            async for chunk in request.stream():
                written += len(chunk)
                if written > lora_store.MAX_BYTES:
                    raise ValueError(f"larger than {lora_store.MAX_BYTES / 2**30:.0f} GB (TURBO_MAX_LORA_GB): not a LoRA?")
                f.write(chunk)
        return JSONResponse(await asyncio.to_thread(lora_store.keep, tmp, name, overwrite))
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=415)
    finally:
        tmp.unlink(missing_ok=True)


@mcp.custom_route("/upload.sh", methods=["GET"])
async def upload_script(_request: Request) -> Response:
    """The client upload script with this server's address filled in (it holds no secret)."""
    script = UPLOAD_SCRIPT.read_text().replace("@SERVER_URL@", cfg.public_url.rstrip("/"))
    return Response(script, media_type="text/x-shellscript",
                    headers={"Content-Disposition": 'attachment; filename="upload.sh"'})


@mcp.custom_route("/files/{name}", methods=["GET"])
async def files(request: Request) -> Response:
    name = request.path_params["name"]
    path = cfg.output_dir / name
    if not re.fullmatch(r"[A-Za-z0-9._-]+", name) or not path.is_file():
        return Response(status_code=404)
    return FileResponse(path)


class BearerAuth:
    """Requires `Authorization: Bearer <token>` on everything but /health, /upload.sh (no secret in it) and
    /files (whose names are unguessable: they carry the job's 128-bit id or the upload's hash)."""

    def __init__(self, app, token: str):
        self.app, self.token = app, token.encode()

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and not (scope["path"].startswith(("/health", "/files/")) or scope["path"] == "/upload.sh"):
            headers = dict(scope.get("headers") or [])
            given = headers.get(b"authorization", b"")
            if not hmac.compare_digest(given, b"Bearer " + self.token):
                await JSONResponse({"error": "unauthorized"}, status_code=401,
                                   headers={"WWW-Authenticate": "Bearer"})(scope, receive, send)
                return
        await self.app(scope, receive, send)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=os.environ.get("TURBO_HOST", "0.0.0.0"),
                        help="Interface to listen on (default 0.0.0.0: the whole local network).")
    parser.add_argument("--port", type=int, default=int(os.environ.get("TURBO_PORT", "8765")))
    parser.add_argument("--engine", default=cfg.engine, help="Path to the turbo-engine binary.")
    parser.add_argument("--output-dir", default=str(cfg.output_dir))
    parser.add_argument("--public-url", default=cfg.public_url,
                        help="Base URL clients reach this server at, for result links (default http://<LAN IP>:<port>).")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    cfg.engine, cfg.output_dir = args.engine, Path(args.output_dir).expanduser()
    engine.binary = cfg.engine
    (cfg.output_dir / "inputs").mkdir(parents=True, exist_ok=True)
    if not Path(cfg.engine).is_file():
        raise SystemExit(f"turbo-engine not found at {cfg.engine}; build it with scripts/build-engine.sh")
    cfg.public_url = args.public_url or f"http://{_lan_ip() if args.host in ('0.0.0.0', '::') else args.host}:{args.port}"

    import uvicorn

    # Stateless: no MCP session lives in this process, so clients survive a server restart.
    app = mcp.streamable_http_app(max_request_body_size=MAX_INPUT_BYTES, host=args.host, stateless_http=True)
    if cfg.token:
        app = BearerAuth(app, cfg.token)
    else:
        log.warning("TURBO_MCP_TOKEN is not set: anyone on the network can use this server")
    log.info("MCP endpoint: %s/mcp  (results at %s/files/...)", cfg.public_url, cfg.public_url)
    if cfg.keep_days > 0 or cfg.preview_keep_minutes > 0:
        threading.Thread(target=_cleanup_loop, name="cleanup", daemon=True).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info", timeout_graceful_shutdown=5)


if __name__ == "__main__":
    main()
