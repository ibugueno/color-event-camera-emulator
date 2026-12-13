"""Tensor implementation of the v2e signal path, with one state plane per channel."""

from dataclasses import dataclass
import math

import torch

from .v2e_math import compute_event_map, lin_log, low_pass_filter, rescale_intensity_frame


@dataclass(frozen=True)
class Sensor:
    positive: float = 0.2
    negative: float = 0.2
    cutoff_hz: float = 0.0
    refractory_ns: int = 0

    def __post_init__(self):
        if any(not math.isfinite(v) or v < 1e-6 for v in (self.positive, self.negative)):
            raise ValueError("Contrast thresholds must be finite and at least 1e-6")
        if not math.isfinite(self.cutoff_hz) or self.cutoff_hz < 0 or self.refractory_ns < 0:
            raise ValueError("Cutoff and refractory period must be finite and nonnegative")


class EventOverflow(RuntimeError):
    def __init__(self, count, capacity):
        self.count = count
        super().__init__(f"{count} events exceed the configured per-step limit of {capacity}")


class V2E:
    """Generate int64 rows (x, y, timestamp_ns, polarity, channel).

    Channels 0–2 are RGB and 3 is monochrome. Call from one ordered stream.
    """

    def __init__(self, mode="color", sensors=None, max_events=2_000_000):
        channels = {"color": (0, 1, 2), "mono": (3,), "combined": (0, 1, 2, 3)}
        if mode not in channels or max_events < 1:
            raise ValueError("Invalid mode or event limit")
        self.channels = channels[mode]
        self.sensors = tuple((sensors or {}).get(c, Sensor()) for c in self.channels)
        self.max_events = max_events
        self.reset()

    def reset(self):
        self.reference = self.filtered = self.last_spike = self.previous = None

    def _intensity(self, rgb):
        # OpenCV's 8-bit RGB2GRAY coefficients, using its 15-bit integer path.
        if 3 in self.channels:
            r, g, b = rgb.to(torch.int32).unbind()
            gray = ((9798 * r + 19235 * g + 3735 * b + 16384) >> 15).unsqueeze(0)
            return gray if len(self.channels) == 1 else torch.cat((rgb, gray))
        return rgb

    @torch.inference_mode()
    def feed(self, rgb, timestamp_ns):
        intensity = self._intensity(rgb)
        signal = lin_log(intensity)
        device = signal.device
        if self.previous is None:
            self.reference = signal.clone()
            self.filtered = signal
            self.previous = timestamp_ns
            self.positive = signal.new_tensor([c.positive for c in self.sensors])[:, None, None]
            self.negative = signal.new_tensor([c.negative for c in self.sensors])[:, None, None]
            self.planes = torch.tensor(self.channels, device=device)
            if any(c.refractory_ns for c in self.sensors):
                self.last_spike = torch.full_like(signal, -2**62, dtype=torch.int64)
            return torch.empty((0, 5), dtype=torch.int64, device=device)
        if timestamp_ns <= self.previous or signal.shape != self.reference.shape:
            raise ValueError("v2e requires increasing timestamps and a fixed shape")

        dt = timestamp_ns - self.previous
        if any(c.cutoff_hz for c in self.sensors):
            filtered = torch.stack([
                low_pass_filter(frame, old, rescale_intensity_frame(linear.double()), dt * 1e-9, cfg.cutoff_hz)
                for frame, old, linear, cfg in zip(signal, self.filtered, intensity, self.sensors)
            ])
        else:
            filtered = signal

        pos, neg = compute_event_map((filtered - self.reference).float(), self.positive, self.negative)
        counts = pos + neg
        maxima = counts.amax(dim=(1, 2))
        total = int(counts.sum())
        if total > self.max_events:
            raise EventOverflow(total, self.max_events)

        _, h, w = counts.shape
        plane_size = h * w
        flat = counts.flatten()
        offset = flat.cumsum(0) - flat
        pixel = torch.repeat_interleave(flat, output_size=total).long()
        rank = torch.arange(total, device=device) - offset[pixel] + 1
        plane = torch.div(pixel, plane_size, rounding_mode="floor")
        times = self.previous + (rank.double() * dt / maxima[plane]).round().long().clamp_(min=1, max=dt)
        is_positive = pos.flatten()[pixel] != 0

        if self.last_spike is not None:
            # Preserve v2e's conditional refractory filtering and reference update.
            keep = torch.ones(total, dtype=torch.bool, device=device)
            history = self.last_spike.clone().flatten()
            for index, cfg in enumerate(self.sensors):
                if not cfg.refractory_ns or cfg.refractory_ns * int(maxima[index]) <= dt:
                    continue
                for step in range(1, int(maxima[index]) + 1):
                    candidates = (plane == index) & (rank == step)
                    selected = candidates & (times - history[pixel] > cfg.refractory_ns)
                    keep &= ~candidates | selected
                    history[pixel[selected]] = times[selected]
            pos = torch.zeros_like(flat)
            neg = torch.zeros_like(flat)
            pos.scatter_add_(0, pixel, (keep & is_positive).to(pos.dtype))
            neg.scatter_add_(0, pixel, (keep & ~is_positive).to(neg.dtype))
            pos, neg = pos.view_as(counts), neg.view_as(counts)
            pixel, times, plane, is_positive = pixel[keep], times[keep], plane[keep], is_positive[keep]
            self.last_spike = history.view_as(counts)

        self.reference.add_(pos * self.positive).sub_(neg * self.negative)
        self.filtered = filtered
        self.previous = timestamp_ns
        order = times.argsort(stable=True)
        return torch.stack((pixel % w, torch.div(pixel % plane_size, w, rounding_mode="floor"), times,
                            is_positive.long() * 2 - 1, self.planes[plane]), dim=1)[order]
