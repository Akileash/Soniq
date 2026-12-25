"""Naming the sound: YAMNet, an open model from Google trained on AudioSet (521 everyday sound classes).

Soniq never matches against a fixed list of its own; it reports whatever YAMNet hears, top 3 with scores.
"""
from __future__ import annotations

import os
import zipfile
from dataclasses import dataclass

import numpy as np

DEFAULT_MODEL = os.environ.get(
    "SONIQ_YAMNET", os.path.join(os.path.dirname(__file__), "..", "models", "yamnet.tflite")
)
WINDOW = 15_600  # 0.975 s at 16 kHz, YAMNet's input size


# YAMNet's names for sounds that mean there could be water on the floor near them
WATER = {"Water", "Liquid", "Drip", "Pour", "Trickle, dribble", "Gush", "Fill (with liquid)", "Splash, splatter", "Slosh",
         "Spray", "Gurgling", "Water tap, faucet", "Sink (filling or washing)", "Bathtub (filling or washing)", "Toilet flush",
         "Pump (liquid)", "Rain", "Raindrop", "Rain on surface", "Stream", "Waterfall"}


@dataclass
class Label:
    name: str
    score: float

    def __str__(self) -> str:
        return f"{self.name} ({self.score:.2f})"


class SoundNamer:
    def __init__(self, model_path: str = DEFAULT_MODEL):
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:  # older runtimes
            from tflite_runtime.interpreter import Interpreter  # type: ignore
        self.path = os.path.abspath(model_path)
        with zipfile.ZipFile(self.path) as z:  # the class names are packed inside the .tflite
            txt = [n for n in z.namelist() if n.endswith(".txt")][0]
            self.labels = [s.strip() for s in z.read(txt).decode().splitlines() if s.strip()]
        self._it = Interpreter(model_path=self.path)
        self._it.allocate_tensors()
        self._in = self._it.get_input_details()[0]
        self._out = self._it.get_output_details()[0]

    def scores(self, clip: np.ndarray) -> np.ndarray:
        clip = np.asarray(clip, dtype=np.float32)
        if clip.size < WINDOW:
            clip = np.pad(clip, (0, WINDOW - clip.size))
        rows = []
        for start in range(0, clip.size - WINDOW + 1, WINDOW // 2):
            self._it.set_tensor(self._in["index"], clip[start : start + WINDOW].reshape(self._in["shape"]))
            self._it.invoke()
            rows.append(self._it.get_tensor(self._out["index"]).reshape(-1))
        return np.mean(rows, axis=0)

    def name(self, clip: np.ndarray, top: int = 3, skip=("Silence", "Inside, small room", "Inside, large room or hall")) -> list[Label]:
        s = self.scores(clip)
        out = []
        for i in np.argsort(s)[::-1]:
            if self.labels[i] in skip:
                continue
            out.append(Label(self.labels[i], float(s[i])))
            if len(out) == top:
                break
        return out
