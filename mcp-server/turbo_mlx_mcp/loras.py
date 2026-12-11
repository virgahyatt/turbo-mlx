"""The server's LoRA files: a folder of .safetensors (TURBO_LORA_DIR, by default ~/TurboMLX/loras) that clients
fill with upload.sh (POST /loras) or the download_lora tool, and name in a generation's `loras`.

LoRAs are kept until deleted (the outputs' expiry does not touch them). Each file is checked when it arrives: a
safetensors header with LoRA matrices in it. What it was trained for is read from that header too (the trainer's
metadata when there is some, else the spelling of its keys), as a hint: the engine decides when it applies it.
"""

from __future__ import annotations

import json
import os
import re
import struct
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

MAX_BYTES = int(float(os.environ.get("TURBO_MAX_LORA_GB", "4")) * 2**30)
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,150}\.safetensors")
# Matrix names a LoRA file uses (Kohya, PEFT / diffusers, LyCORIS).
LORA_KEY = re.compile(r"(lora_down|lora_up|lora_A|lora_B|lora\.down|lora\.up|hada_w1|lokr_w1)")


def folder() -> Path:
    path = Path(os.environ.get("TURBO_LORA_DIR", str(Path.home() / "TurboMLX" / "loras"))).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return path


def clean_name(name: str) -> str:
    """A file name safe on disk and in a URL: the base name, other characters as '_', ending in .safetensors."""
    base = Path(urllib.parse.unquote(name.strip())).name
    stem = base[: -len(".safetensors")] if base.lower().endswith(".safetensors") else base
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem)
    stem = re.sub(r"_{2,}", "_", stem).strip("._-")[:140] or "lora"
    return f"{stem}.safetensors"


def find(ref: str) -> Path:
    """A stored LoRA by its name, with or without .safetensors (case-insensitive when unambiguous)."""
    ref = ref.strip()
    if "/" in ref:
        ref = ref.rsplit("/", 1)[1]
    name = ref if ref.lower().endswith(".safetensors") else f"{ref}.safetensors"
    path = folder() / name
    if NAME.fullmatch(name) and path.is_file():
        return path
    matches = [p for p in folder().glob("*.safetensors") if p.name.lower() == name.lower()]
    if len(matches) == 1:
        return matches[0]
    have = ", ".join(sorted(p.stem for p in folder().glob("*.safetensors"))) or "none yet"
    raise ValueError(f"no LoRA named {ref!r} on the server (have: {have}). Upload one with ./upload.sh "
                     "file.safetensors, or fetch one with download_lora.")


# ---------------------------------------------------------------- reading a file's header

def header(path: Path) -> dict[str, Any]:
    """The safetensors header (tensor names → dtype/shape, and `__metadata__`), without reading the tensors."""
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError("not a safetensors file (too short)")
        (size,) = struct.unpack("<Q", raw)
        if size <= 0 or size > 100 * 2**20:
            raise ValueError("not a safetensors file (bad header size)")
        text = f.read(size)
    try:
        parsed = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError("not a safetensors file (unreadable header)") from e
    if not isinstance(parsed, dict):
        raise ValueError("not a safetensors file")
    return parsed


def _guess_base(keys: Iterable[str]) -> str | None:
    """Which kind of model a LoRA's keys are spelled for, roughly."""
    joined = "\n".join(keys)
    if "lora_te2_" in joined or "text_encoder_2." in joined or re.search(r"(input_blocks|output_blocks)[._]\d", joined):
        return "sdxl" if ("lora_te2_" in joined or "text_encoder_2." in joined or "input_blocks_7" in joined
                          or "input_blocks.7" in joined) else "sd"
    if re.search(r"(lora_unet_|unet\.)(down|up)_blocks", joined):
        return "sdxl" if "text_encoder_2" in joined or "lora_te2_" in joined else "sd-or-sdxl"
    if "audio_attn" in joined or "audio_ff" in joined or "video_to_audio" in joined:
        return "ltx-2"
    # Wan 2.x: `blocks.N.self_attn` / `cross_attn` (official naming) or `blocks.N.attn2` with `ffn.net` (diffusers').
    if re.search(r"(?<![a-z_])blocks[._]\d+[._](self_attn|cross_attn)", joined) or (
            re.search(r"(?<![a-z_])blocks[._]\d+[._]attn2", joined) and "ffn.net" in joined):
        return "wan"
    if "img_mod" in joined or "txt_mlp" in joined or "img_mlp" in joined:
        return "qwen-image"
    if "adaLN_modulation" in joined and ("noise_refiner" in joined or "context_refiner" in joined or ".feed_forward." in joined):
        return "z-image"
    if "double_blocks" in joined or "single_blocks" in joined or "single_transformer_blocks" in joined:
        return "flux"
    return None


def describe(path: Path) -> dict[str, Any]:
    """Name, size, what it looks trained for, and its most frequent training tags (Kohya's metadata)."""
    info: dict[str, Any] = {"name": path.stem, "file": path.name, "size_mb": round(path.stat().st_size / 2**20, 1)}
    try:
        head = header(path)
    except (OSError, ValueError) as e:
        info["error"] = str(e)
        return info
    meta = head.pop("__metadata__", None) or {}
    keys = [k for k in head if LORA_KEY.search(k)]
    info["layers"] = len({re.split(r"\.(lora|hada|lokr|alpha)", k)[0] for k in keys})
    base = meta.get("modelspec.architecture") or meta.get("ss_base_model_version")
    guess = _guess_base(head)
    info["trained_for"] = base or guess or "unknown"
    if any("hada_w1" in k for k in keys):
        info["kind"] = "LoHa (not supported yet)"
    elif any("lokr_w1" in k for k in keys):
        info["kind"] = "LoKr (not supported yet)"
    elif any(k.endswith(".dora_scale") for k in head):
        info["kind"] = "DoRA (not supported yet)"
    tags = Counter()
    with_tags = meta.get("ss_tag_frequency")
    if with_tags:
        try:
            for folder_tags in json.loads(with_tags).values():
                tags.update({t.strip(): n for t, n in folder_tags.items()})
        except (json.JSONDecodeError, AttributeError):
            pass
    if tags:
        info["training_tags"] = [t for t, _ in tags.most_common(12)]
    for key in ("modelspec.title", "ss_output_name"):
        if meta.get(key):
            info["title"] = meta[key]
            break
    for key in ("modelspec.trigger_phrase", "ss_trigger_words"):
        if meta.get(key):
            info["trigger"] = meta[key]
            break
    return info


def check(path: Path) -> dict[str, Any]:
    """Refuses a file that is not a safetensors LoRA; returns its description."""
    head = header(path)
    if not any(LORA_KEY.search(k) for k in head if k != "__metadata__"):
        raise ValueError("this safetensors file has no LoRA matrices (lora_down/lora_up, lora_A/lora_B): "
                         "is it a full checkpoint rather than a LoRA?")
    return describe(path)


def all_loras() -> list[dict[str, Any]]:
    return [describe(p) for p in sorted(folder().glob("*.safetensors"), key=lambda p: p.name.lower())]


# ---------------------------------------------------------------- storing

def _unique(name: str, overwrite: bool) -> Path:
    path = folder() / name
    if overwrite or not path.exists():
        return path
    stem = path.stem
    for i in range(2, 1000):
        candidate = folder() / f"{stem}-{i}.safetensors"
        if not candidate.exists():
            return candidate
    raise ValueError("too many LoRAs with this name")


def incoming() -> Path:
    """A new temporary file in the folder for a LoRA on its way in (hidden from the listing)."""
    fd, name = tempfile.mkstemp(dir=folder(), prefix=".incoming-", suffix=".safetensors")
    os.close(fd)
    return Path(name)


def keep(tmp: Path, name: str, overwrite: bool = False) -> dict[str, Any]:
    """Checks a received file and moves it into the folder under `name`: an identical file already there is
    reused; a different one with the same name gets a numbered name unless `overwrite`. The temporary file is
    gone afterwards either way."""
    try:
        if tmp.stat().st_size == 0:
            raise ValueError("empty file")
        check(tmp)
        name = clean_name(name)
        existing = folder() / name
        if existing.is_file() and existing.stat().st_size == tmp.stat().st_size and _same(existing, tmp):
            return {**describe(existing), "status": "already on the server"}
        target = _unique(name, overwrite)
        tmp.chmod(0o644)
        os.replace(tmp, target)
        return {**describe(target), "status": "stored"}
    finally:
        tmp.unlink(missing_ok=True)


def store(chunks: Iterable[bytes], name: str, overwrite: bool = False,
          progress: Callable[[int], None] | None = None) -> dict[str, Any]:
    """Writes a LoRA from a stream of bytes, then `keep`s it."""
    tmp = incoming()
    written = 0
    try:
        with open(tmp, "wb") as f:
            for chunk in chunks:
                written += len(chunk)
                if written > MAX_BYTES:
                    raise ValueError(f"larger than {MAX_BYTES / 2**30:.0f} GB (TURBO_MAX_LORA_GB): not a LoRA?")
                f.write(chunk)
                if progress:
                    progress(written)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return keep(tmp, name, overwrite)


def _same(a: Path, b: Path) -> bool:
    with open(a, "rb") as fa, open(b, "rb") as fb:
        while True:
            x, y = fa.read(1 << 20), fb.read(1 << 20)
            if x != y:
                return False
            if not x:
                return True


def delete(ref: str) -> str:
    path = find(ref)
    path.unlink()
    return path.name


# ---------------------------------------------------------------- downloading

def _source(url: str) -> tuple[str, dict[str, str]]:
    """The URL to fetch and its headers: Hugging Face page links become file links, with HF_TOKEN when set;
    Civitai's with CIVITAI_TOKEN."""
    url = url.strip()
    if not url.startswith(("http://", "https://")):
        # "user/repo/file.safetensors" or "user/repo:file.safetensors": a Hugging Face repo's file.
        m = re.fullmatch(r"([\w.-]+/[\w.-]+)[/:](.+\.safetensors)", url)
        if not m:
            raise ValueError("give an http(s) URL (Hugging Face, Civitai or any direct link) or 'user/repo/file.safetensors'")
        url = f"https://huggingface.co/{m.group(1)}/resolve/main/{m.group(2)}"
    parsed = urllib.parse.urlparse(url)
    headers = {"User-Agent": "turbo-mlx-mcp"}
    host = parsed.hostname or ""
    if host.endswith("huggingface.co"):
        url = url.replace("/blob/", "/resolve/", 1)
        if os.environ.get("HF_TOKEN"):
            headers["Authorization"] = f"Bearer {os.environ['HF_TOKEN']}"
    elif host.endswith("civitai.com"):
        # A model page (civitai.com/models/<id>?modelVersionId=<v>) → its download link.
        if m := re.search(r"modelVersionId=(\d+)", url):
            url = f"https://civitai.com/api/download/models/{m.group(1)}"
        elif re.fullmatch(r"/models/\d+(/.*)?", parsed.path):
            raise ValueError("a Civitai model page: give its download link (right-click Download → copy link), "
                             "or the page URL with ?modelVersionId=…")
        if os.environ.get("CIVITAI_TOKEN"):
            headers["Authorization"] = f"Bearer {os.environ['CIVITAI_TOKEN']}"
    return url, headers


def _filename(response, url: str) -> str:
    disposition = response.headers.get("Content-Disposition") or ""
    if m := re.search(r"filename\*=UTF-8''([^;]+)", disposition):
        return urllib.parse.unquote(m.group(1))
    if m := re.search(r'filename="?([^";]+)"?', disposition):
        return m.group(1)
    return Path(urllib.parse.urlparse(response.geturl() or url).path).name or "lora.safetensors"


class Download:
    """One LoRA download, run in a thread; the tool waits on it and reports `done` bytes of `total`."""

    def __init__(self, url: str, name: str | None, overwrite: bool):
        self.url, self.name, self.overwrite = url, name, overwrite
        self.done = 0
        self.total: int | None = None
        self.result: dict[str, Any] | None = None
        self.error: str | None = None
        self.started = time.monotonic()

    def run(self) -> None:
        try:
            url, headers = _source(self.url)
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=60) as r:  # noqa: S310
                length = r.headers.get("Content-Length")
                self.total = int(length) if length and length.isdigit() else None
                if self.total and self.total > MAX_BYTES:
                    raise ValueError(f"{self.total / 2**30:.1f} GB is larger than {MAX_BYTES / 2**30:.0f} GB "
                                     "(TURBO_MAX_LORA_GB): not a LoRA?")
                name = self.name or _filename(r, url)

                def chunks():
                    while chunk := r.read(1 << 20):
                        yield chunk

                def progress(n: int) -> None:
                    self.done = n

                self.result = store(chunks(), name, self.overwrite, progress)
        except urllib.error.HTTPError as e:
            hint = ""
            if e.code in (401, 403):
                hint = (" (needs a token: set CIVITAI_TOKEN for Civitai, or HF_TOKEN for a gated Hugging Face repo, "
                        "in the server's env file)")
            self.error = f"download failed: HTTP {e.code}{hint}"
        except Exception as e:  # noqa: BLE001
            self.error = str(e) or type(e).__name__

    def copy_from(self, path: Path) -> None:
        """For a file already on this Mac (TURBO_ALLOW_LOCAL_PATHS)."""
        try:
            with open(path, "rb") as f:
                self.result = store(iter(lambda: f.read(1 << 20), b""), self.name or path.name, self.overwrite)
        except Exception as e:  # noqa: BLE001
            self.error = str(e) or type(e).__name__

