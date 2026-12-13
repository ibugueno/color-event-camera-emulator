"""Bounded acquisition, ordered GPU processing and publication."""

from dataclasses import dataclass, replace
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import monotonic_ns

from .event_generation.sensor import EventOverflow

import torch


@dataclass(frozen=True)
class Frame:
    rgb: torch.Tensor
    timestamp_ns: int
    received_ns: int
    discontinuity: bool = False


@dataclass
class StreamStats:
    acquired: int = 0
    processed: int = 0
    packets: int = 0
    events: int = 0
    frame_queue_peak: int = 0
    packet_queue_peak: int = 0
    last_completed_ns: int = 0
    last_published_ns: int = 0
    dropped_frames: int = 0
    dropped_events: int = 0


def run_stream(source, emulator, publish, *, frame_capacity=4, packet_capacity=2,
               stall_seconds=30, overflow="block", publish_delay_ns=0, stats=None):
    """Run to EOF. A stage failure cancels peers and is propagated to the caller.

    Blocking applies backpressure to the source. Abort reports queue overflow
    as a fatal exception. The source must support finite reads for prompt exit.
    """
    if min(frame_capacity, packet_capacity) < 1 or stall_seconds <= 0:
        raise ValueError("Queue capacities and stall timeout must be positive")
    if overflow not in ("block", "abort") or publish_delay_ns < 0:
        raise ValueError("Invalid overflow policy or publication delay")

    frames, packets = Queue(frame_capacity), Queue(packet_capacity)
    stopped, failures = Event(), Queue()
    stats = StreamStats() if stats is None else stats
    eof = object()
    device = torch.device(emulator.interpolator.device)
    gpu = device.type == "cuda"

    def put(queue, value, stage):
        while not stopped.is_set():
            try:
                queue.put(value, timeout=min(0.1, stall_seconds) if overflow == "block"
                          or value is eof else 0)
                return True
            except Full:
                if overflow == "abort" and value is not eof:
                    if queue is frames:
                        stats.dropped_frames += 1
                    else:
                        stats.dropped_events += len(value.events)
                    raise RuntimeError(f"{stage} queue overflow")
        return False

    def take(queue, stage):
        deadline = monotonic_ns() + int(stall_seconds * 1e9)
        while not stopped.is_set():
            try:
                return queue.get(timeout=min(0.1, stall_seconds))
            except Empty:
                if monotonic_ns() > deadline:
                    raise TimeoutError(f"{stage} stalled")
        return eof

    def acquire():
        for frame in source:
            stats.acquired += 1
            if gpu and frame.rgb.device.type == "cpu" and not frame.rgb.is_pinned():
                frame = replace(frame, rgb=frame.rgb.pin_memory())
            if not put(frames, frame, "acquisition"):
                return
            stats.frame_queue_peak = max(stats.frame_queue_peak, frames.qsize())
        put(frames, eof, "acquisition")

    def process():
        transfer = torch.cuda.Stream(device=device) if gpu else None
        while (frame := take(frames, "acquisition")) is not eof:
            try:
                packet = emulator.push(frame.rgb, frame.timestamp_ns,
                                       discontinuity=frame.discontinuity, received_ns=frame.received_ns)
            except EventOverflow as exc:
                stats.dropped_events += exc.count
                raise
            stats.processed += 1
            if packet is not None:
                if not put(packets, packet.download(transfer), "publication"):
                    return
                stats.packet_queue_peak = max(stats.packet_queue_peak, packets.qsize())
        put(packets, eof, "publication")

    def guard(worker):
        try:
            worker()
        except Exception as exc:
            failures.put(exc)
            stopped.set()

    workers = [Thread(target=guard, args=(worker,), daemon=True, name=name)
               for name, worker in (("acquisition", acquire), ("processing", process))]
    for worker in workers:
        worker.start()

    try:
        while (packet := take(packets, "processing")) is not eof:
            packet.wait()
            stats.last_completed_ns = monotonic_ns()
            delay = packet.context_received_ns + publish_delay_ns - stats.last_completed_ns
            if delay > 0 and stopped.wait(delay / 1e9):
                break
            publish(packet)
            stats.last_published_ns = monotonic_ns()
            stats.packets += 1
            stats.events += len(packet.events)
        if not failures.empty():
            raise failures.get()
    finally:
        stopped.set()
        for worker in workers:
            worker.join(timeout=min(1, stall_seconds))
    return stats
