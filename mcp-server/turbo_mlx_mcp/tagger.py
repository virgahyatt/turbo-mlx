"""Danbooru tags for pictures with SmilingWolf's WD tagger v3 (ONNX, on the CPU), to caption LoRA training pictures.

Preprocessing as SmilingWolf's own demo (wd-tagger Space): transparency over white, padded to a white square,
resized (bicubic) to the model's input, RGB → BGR, float32 0-255. General tags above `threshold`, character tags
above `character_threshold`, most confident first; underscores become spaces except in kaomoji.
"""

from __future__ import annotations

import csv
import threading
from dataclasses import dataclass
from pathlib import Path

KAOMOJI = {"0_0", "(o)_(o)", "+_+", "+_-", "._.", "<o>_<o>", "<|>_<|>", "=_=", ">_<", "3_3", "6_9", ">_o", "@_@",
           "^_^", "o_o", "u_u", "x_x", "|_|", "||_||"}


@dataclass
class Tags:
    general: list[tuple[str, float]]
    characters: list[tuple[str, float]]
    rating: str

    def caption(self, trigger: str | None = None, exclude: set[str] | None = None) -> str:
        exclude = exclude or set()
        names = [n for n, _ in self.characters + self.general if n not in exclude]
        if trigger:
            names = [trigger] + [n for n in names if n != trigger]
        return ", ".join(names)


class Tagger:
    def __init__(self, folder: Path):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.log_severity_level = 3
        self.session = ort.InferenceSession(str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.size = int(inp.shape[1])
        self.names: list[str] = []
        self.categories: list[int] = []
        with open(folder / "selected_tags.csv", newline="") as f:
            for row in csv.DictReader(f):
                name = row["name"]
                self.names.append(name if name in KAOMOJI else name.replace("_", " "))
                self.categories.append(int(row["category"]))

    def _pixels(self, path: str):
        import numpy as np
        from PIL import Image, ImageOps

        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            im = im.convert("RGBA")
            canvas = Image.new("RGBA", im.size, (255, 255, 255, 255))
            canvas.alpha_composite(im)
            rgb = canvas.convert("RGB")
        side = max(rgb.size)
        square = Image.new("RGB", (side, side), (255, 255, 255))
        square.paste(rgb, ((side - rgb.width) // 2, (side - rgb.height) // 2))
        if side != self.size:
            square = square.resize((self.size, self.size), Image.BICUBIC)
        array = np.asarray(square, dtype=np.float32)[:, :, ::-1]  # BGR
        return np.ascontiguousarray(array[None])

    def tag(self, path: str, threshold: float = 0.35, character_threshold: float = 0.85) -> Tags:
        probs = self.session.run(None, {self.input_name: self._pixels(path)})[0][0]
        general, characters, ratings = [], [], []
        for name, category, p in zip(self.names, self.categories, probs):
            p = float(p)
            if category == 9:
                ratings.append((name, p))
            elif category == 4 and p >= character_threshold:
                characters.append((name, round(p, 3)))
            elif category == 0 and p >= threshold:
                general.append((name, round(p, 3)))
        general.sort(key=lambda t: -t[1])
        characters.sort(key=lambda t: -t[1])
        return Tags(general, characters, max(ratings, key=lambda t: t[1])[0] if ratings else "")


_lock = threading.Lock()
_cached: tuple[Path, Tagger] | None = None


def get(folder: Path) -> Tagger:
    """The tagger for a downloaded snapshot, loaded once."""
    global _cached
    with _lock:
        if _cached is None or _cached[0] != folder:
            _cached = (folder, Tagger(folder))
        return _cached[1]
