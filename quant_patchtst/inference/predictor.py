from copy import deepcopy
from dataclasses import dataclass
from threading import Lock

import numpy as np
import torch

from .inputs import WindowMetadata, metadata_rows, windows


@dataclass(frozen=True)
class Prediction:
    model_id: str
    tasks: tuple[str, ...]
    logits: dict[str, np.ndarray]
    scores: dict[str, np.ndarray]
    metadata: tuple[WindowMetadata, ...] | None

    @property
    def probabilities(self):
        """Sigmoid scores; no calibration has been fitted."""
        return self.scores


class Predictor:
    def __init__(self, module, device, metadata):
        self._model = module
        self._device = device
        self._metadata = metadata
        self._lock = Lock()

    @property
    def device(self):
        """Execution device used for forward calls."""
        return self._device

    @property
    def metadata(self):
        return deepcopy(self._metadata)

    def predict(self, *, log_closes, metadata=None):
        """Predict from natural log-close values, oldest first."""
        return self._predict(windows(log_closes, raw=False), metadata)

    def predict_from_closes(self, *, closes, metadata=None):
        """Predict from positive raw close prices (natural log applied once)."""
        return self._predict(windows(closes, raw=True), metadata)

    def _predict(self, x, metadata):
        rows = metadata_rows(metadata, len(x), self._metadata["dib_config"])
        tasks = self._model.tasks
        values = np.empty((len(x), len(tasks)), dtype=np.float32)
        # RevIN stores its statistics on the instance. A whole forward, including
        # transfer back to host, finishes before another call can use that instance.
        with self._lock, torch.inference_mode(), torch.autocast(self._device.type, enabled=False):
            for start in range(0, len(x), 256):
                part = x[start:start + 256]
                values[start:start + len(part)] = self._model(
                    torch.from_numpy(part).to(self._device)).cpu().numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError("model produced nonfinite output")
        z = values.astype(np.float64)
        exp = np.exp(-np.abs(z))
        scores = np.where(z >= 0, 1 / (1 + exp), exp / (1 + exp))
        return Prediction(self._metadata["model_id"], tasks, dict(zip(tasks, values.T)),
                          dict(zip(tasks, scores.T)), rows)
