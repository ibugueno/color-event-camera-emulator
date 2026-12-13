"""Timestamped streaming FLAVR and device-resident event generation."""

from collections import deque
from dataclasses import dataclass, replace
from time import monotonic_ns

import torch

from .event_generation.sensor import V2E


@dataclass(frozen=True)
class Packet:
    events: torch.Tensor
    start_ns: int
    end_ns: int
    context_ns: int
    context_received_ns: int
    ready: torch.cuda.Event | None = None
    width: int = 0
    height: int = 0
    measurements: tuple = ()

    def stage_ms(self):
        self.wait()
        return {name: (begin.elapsed_time(end) if isinstance(begin, torch.cuda.Event)
                       else (end - begin) / 1e6)
                for name, begin, end in self.measurements}

    def download(self, stream=None):
        """Queue a packed D2H copy and return its completion fence."""
        if not self.events.is_cuda:
            return self
        stream = stream or torch.cuda.current_stream(self.events.device)
        with torch.cuda.stream(stream):
            if self.ready is not None:
                stream.wait_event(self.ready)
            host = torch.empty_like(self.events, device="cpu", pin_memory=True)
            begin = _mark(self.events.device) if self.measurements else None
            host.copy_(self.events, non_blocking=True)
            self.events.record_stream(stream)
            copied = _mark(self.events.device) if begin is not None else stream.record_event()
        measurements = self.measurements + (("download", begin, copied),) if begin is not None else ()
        return replace(self, events=host, ready=copied, measurements=measurements)

    def wait(self):
        if self.ready is not None:
            self.ready.synchronize()
        return self.events


def _mark(device):
    if torch.device(device).type == "cuda":
        with torch.cuda.device(device):
            point = torch.cuda.Event(enable_timing=True)
            point.record()
        return point
    return monotonic_ns()


class Emulator:
    """Single-consumer emulator with one lookahead frame beyond each interval."""

    def __init__(self, interpolator, sensor: V2E, *, profile=False):
        self.interpolator = interpolator
        self.sensor = sensor
        self.profile = profile
        self.frames = deque(maxlen=4)
        self.last_timestamp = None

    @torch.inference_mode()
    def push(self, rgb, timestamp_ns: int, *, discontinuity=False, received_ns=None):
        """Accept an RGB HWC uint8 tensor and a signed 64-bit nanosecond timestamp."""
        received_ns = monotonic_ns() if received_ns is None else received_ns
        if type(timestamp_ns) is not int or not 0 <= timestamp_ns < 2**63:
            raise ValueError("Expected a nonnegative int64 timestamp in nanoseconds")
        if self.last_timestamp is not None and timestamp_ns <= self.last_timestamp:
            raise ValueError("Acquisition timestamps must be strictly increasing")
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or min(rgb.shape[:2]) < 1 or rgb.dtype != torch.uint8:
            raise ValueError("Input must be a nonempty HWC uint8 RGB tensor")
        if self.frames and not discontinuity and rgb.shape != self.frames[-1][1].shape:
            raise ValueError("A resolution change requires a discontinuity")
        if discontinuity:
            self.frames.clear()
            self.sensor.reset()

        device = self.interpolator.device
        upload_start = _mark(device) if self.profile else None
        raw = rgb.to(self.interpolator.device, non_blocking=True).permute(2, 0, 1)
        self.frames.append((timestamp_ns, rgb, raw, raw.float().mul_(1 / 255)))
        upload_end = _mark(device) if self.profile else None
        self.last_timestamp = timestamp_ns
        if len(self.frames) < 4:
            return None

        left, right = self.frames[1], self.frames[2]
        start, end = left[0], right[0]
        factor = self.interpolator.factor
        try:
            if end - start < factor:
                raise ValueError("The middle interval must span at least factor nanoseconds")
            warmup = getattr(self.interpolator, "warmup", None)
            warmed_shapes = getattr(self.interpolator, "warmed_shapes", ())
            if warmup is not None and (rgb.shape[0], rgb.shape[1]) not in warmed_shapes:
                warmup(rgb.shape[0], rgb.shape[1], passes=1)
            inference_start = _mark(device) if self.profile else None
            interpolated = self.interpolator([frame[3] for frame in self.frames])
            inference_end = _mark(device) if self.profile else None
            if len(interpolated) != factor - 1:
                raise ValueError("FLAVR must produce factor - 1 intermediate frames")
            if self.sensor.previous is None:
                self.sensor.feed(left[2], start)
            packets = [
                self.sensor.feed((frame * 255).clamp_(0, 255).round_().byte(),
                                 start + (end - start) * step // factor)
                for step, frame in enumerate(interpolated, 1)
            ]
            packets.append(self.sensor.feed(right[2], end))
            events = torch.cat(packets)
            ready = torch.cuda.current_stream(events.device).record_event() if events.is_cuda else None
            measurements = ()
            if self.profile:
                measurements = (
                    ("upload_and_normalization", upload_start, upload_end),
                    ("flavr", inference_start, inference_end),
                    ("event_generation_and_compaction", inference_end, _mark(device)),
                )
                if events.is_cuda:
                    ready = measurements[-1][2]
            return Packet(events, start, end, timestamp_ns, received_ns, ready,
                          rgb.shape[1], rgb.shape[0], measurements)
        except Exception:
            self.frames.clear()
            self.sensor.reset()
            raise
