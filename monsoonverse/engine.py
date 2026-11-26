"""TwinEngine: the single entry point the server calls.

simulate(init_states, doy_sincos, steps, perturbation) -> [steps, 6, 32, 36] in physical units, always finite and valid.

Model chain (first that works wins):
  1. the neural twin (weights/twin.pt), if present
  2. damped anomaly persistence (weights/dap_coef.npz)
  3. emergency: the last input day held fixed, clamped to physical ranges
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from .fallback import DampedAnomalyPersistence, clamp_physical

WEIGHTS = Path(__file__).resolve().parents[1] / "weights"
STATE_SHAPE = (3, 6, 32, 36)
PERT_SHAPE = (6, 32, 36)


class TwinEngine:
    def __init__(self, weights_dir: Path = WEIGHTS):
        self.dap = DampedAnomalyPersistence.load(weights_dir)
        self.clim = self.dap.clim
        self.models = []
        if (weights_dir / "twin.pt").exists():
            from .twin import NeuralTwin
            twin = NeuralTwin(weights_dir / "twin.pt", self.clim, weights_dir / "calibration.json")
            self.models.append(("MonsoonVerse-VAYU", twin))
        self.models.append(("MonsoonVerse-DAP", self.dap))
        self.name = self.models[0][0]

    def simulate(self, init_states, doy_sincos, steps: int, perturbation=None) -> np.ndarray:
        init = np.nan_to_num(np.asarray(init_states, dtype="f4"))
        pert = None if perturbation is None else np.nan_to_num(np.asarray(perturbation, dtype="f4"))
        for name, model in self.models:
            try:
                out = model.simulate(init, doy_sincos, steps, pert)
                if out.shape == (steps,) + PERT_SHAPE and np.isfinite(out).all():
                    return out
                print(f"engine: {name} returned invalid output, trying next model", file=sys.stderr)
            except Exception as e:  # never let a request fail
                print(f"engine: {name} error {type(e).__name__}: {e}", file=sys.stderr)
        return emergency(init, steps, pert)


def emergency(init: np.ndarray, steps: int, pert=None) -> np.ndarray:
    last = init[-1].copy()
    if pert is not None and np.any(pert):
        last = last + pert
    return clamp_physical(np.repeat(last[None], steps, axis=0))
