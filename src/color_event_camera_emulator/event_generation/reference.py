"""Adapter for the original v2e simulator and its optional sensor models."""

import numpy as np
import torch

from .sensor import EventOverflow, V2E


class ReferenceV2E:
    """Use a v2e checkout on PYTHONPATH with its dependencies installed.

    v2e accepts NumPy images and returns NumPy events. Each color plane gets
    a separate upstream emulator. Times use seconds relative to stream start.
    """

    def __init__(self, mode="color", sensors=None, options=None, max_events=2_000_000):
        self.preprocess = V2E(mode, sensors=sensors, max_events=max_events)
        self.max_events = max_events
        self.options = dict(options or {})
        self.reset()

    def reset(self):
        if hasattr(self, "emulators"):
            for emulator in self.emulators:
                emulator.reset()
        else:
            self.emulators = ()
        self.epoch = self.previous = None

    @torch.inference_mode()
    def feed(self, rgb, timestamp_ns):
        if not self.emulators:
            from v2ecore.emulator import EventEmulator

            self.emulators = tuple(
                EventEmulator(**{
                    "sigma_thres": 0.0, "leak_rate_hz": 0.0,
                    "pos_thres": cfg.positive, "neg_thres": cfg.negative,
                    "cutoff_hz": cfg.cutoff_hz, "refractory_period_s": cfg.refractory_ns * 1e-9,
                    **self.options, "device": "cpu",
                }) for cfg in self.preprocess.sensors
            )
        if self.epoch is None:
            self.epoch = timestamp_ns
        elapsed = (timestamp_ns - self.epoch) * 1e-9
        rows = []
        for channel, sensor, plane in zip(self.preprocess.channels, self.emulators,
                                          self.preprocess._intensity(rgb).cpu().numpy()):
            events = sensor.generate_events(plane, elapsed)
            if events is None or not len(events):
                continue
            packed = np.empty((len(events), 5), dtype=np.int64)
            packed[:, :2] = events[:, 1:3]
            # Clamp float32 upstream timestamps to the interval boundaries.
            relative_ns = (events[:, 0].astype(np.float64) * 1e9).round().astype(np.int64)
            lower = 0 if self.previous is None else self.previous - self.epoch + 1
            packed[:, 2] = self.epoch + relative_ns.clip(lower, timestamp_ns - self.epoch)
            packed[:, 3] = events[:, 3]
            packed[:, 4] = channel
            rows.append(packed)
        self.previous = timestamp_ns
        if not rows:
            return torch.empty((0, 5), dtype=torch.int64)
        result = np.concatenate(rows)
        if len(result) > self.max_events:
            self.reset()
            raise EventOverflow(len(result), self.max_events)
        return torch.from_numpy(result[np.argsort(result[:, 2], kind="stable")])
