from collections import Counter
import os
from pathlib import Path
from time import monotonic_ns

import cv2
import numpy as np
import pytest
import torch

from color_event_camera_emulator.event_generation.sensor import EventOverflow, Sensor, V2E
from color_event_camera_emulator.interpolation.model import FLAVR
from color_event_camera_emulator.pipeline import Emulator
from color_event_camera_emulator.stream import Frame, run_stream


class WindowProbe:
    factor = 4
    device = "cpu"

    def __init__(self):
        self.calls = []

    def __call__(self, frames):
        self.calls.append(tuple(round(float(frame[0, 0, 0]) * 255) for frame in frames))
        a, b = frames[1:3]
        return tuple(torch.lerp(a, b, i / self.factor) for i in range(1, self.factor))


def frame(value):
    return torch.full((3, 5, 3), value, dtype=torch.uint8)


def test_middle_intervals_and_discontinuity():
    probe = WindowProbe()
    core = Emulator(probe, V2E())
    for index, ts in enumerate((100, 140, 300)):
        assert core.push(frame(30 * index), ts) is None
    first = core.push(frame(90), 520)
    second = core.push(frame(120), 700)
    assert probe.calls == [(0, 30, 60, 90), (30, 60, 90, 120)]
    assert (first.start_ns, first.end_ns, first.context_ns) == (140, 300, 520)
    assert (second.start_ns, second.end_ns, second.context_ns) == (300, 520, 700)
    assert first.events[:, 2].min() > first.start_ns
    assert second.events[:, 2].min() > first.events[:, 2].max()
    with pytest.raises(ValueError, match="strictly increasing"):
        core.push(frame(120), 700)
    assert core.push(frame(201), 1_500, discontinuity=True) is None
    assert core.sensor.previous is None


def test_stream_modes_and_polarities():
    inputs = [torch.full((3, 3, 5), 20, dtype=torch.uint8)]
    for level in (120, 40, 40, 90):
        rgb = inputs[0].clone()
        rgb[0] = level
        inputs.append(rgb)

    def generate(mode):
        emulator = V2E(mode)
        return [emulator.feed(rgb, i * 91_000_000) for i, rgb in enumerate(inputs)]

    color, mono, both = (generate(mode) for mode in ("color", "mono", "combined"))
    for a, b, c in zip(color, mono, both):
        assert torch.equal(c[c[:, 4] < 3], a)
        assert torch.equal(c[c[:, 4] == 3], b)
        assert (c[1:, 2] >= c[:-1, 2]).all()
    assert color[1].shape[0] > inputs[0][0].numel()
    assert color[1][:, 4].unique().tolist() == [0]
    assert color[1][:, 3].unique().tolist() == [1]
    assert color[2][:, 3].unique().tolist() == [-1]
    assert color[3].shape == (0, 5)


def test_gray_matches_opencv():
    rng = np.random.default_rng(2)
    image = rng.integers(0, 256, (200, 350, 3), dtype=np.uint8)
    expected = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    actual = V2E("mono")._intensity(torch.from_numpy(image).permute(2, 0, 1))
    np.testing.assert_array_equal(expected, actual[0].numpy())


def test_overflow_leaves_sensor_at_previous_frame():
    emulator = V2E("mono", max_events=10)
    emulator.feed(frame(0).permute(2, 0, 1), 0)
    with pytest.raises(EventOverflow) as caught:
        emulator.feed(frame(255).permute(2, 0, 1), 100)
    assert caught.value.count > 10
    assert emulator.previous == 0
    assert emulator.feed(frame(0).permute(2, 0, 1), 101).shape == (0, 5)


def test_refractory_and_cutoff():
    high = frame(255).permute(2, 0, 1)
    low = torch.zeros_like(high)
    filtered = V2E("mono", {3: Sensor(cutoff_hz=1.0)})
    refractory = V2E("mono", {3: Sensor(refractory_ns=10_000_000)})
    normal = V2E("mono")
    for sensor in (filtered, refractory, normal):
        sensor.feed(low, 0)
    assert len(filtered.feed(high, 20_000_000)) < len(normal.feed(high, 20_000_000))
    assert len(refractory.feed(high, 20_000_000)) == 2 * 15


def test_bounded_stream_and_source_error():
    core = Emulator(WindowProbe(), V2E())
    items = [Frame(frame(i * 20), i * 50, monotonic_ns()) for i in range(8)]
    packets = []
    stats = run_stream(iter(items), core, packets.append, frame_capacity=1, packet_capacity=1)
    assert stats.acquired == stats.processed == 8
    assert stats.packets == len(packets) == 5
    assert stats.frame_queue_peak <= 1 and stats.packet_queue_peak <= 1

    def disconnect():
        yield items[0]
        raise OSError("camera disconnected")

    with pytest.raises(OSError, match="camera disconnected"):
        run_stream(disconnect(), Emulator(WindowProbe(), V2E()), packets.append)


@pytest.mark.parametrize("factor", (4, 2, 8))
def test_recovered_checkpoints(factor):
    directory = os.environ.get("FLAVR_TEST_WEIGHTS")
    if directory is None:
        pytest.skip("Set FLAVR_TEST_WEIGHTS to enable the pretrained integration tests")
    torch.set_num_threads(2)
    model = FLAVR(Path(directory) / f"FLAVR_{factor}x.pth", factor)
    model.warmup(3, 5, passes=1)
    core = Emulator(model, V2E("combined"))
    for i in range(5):
        packet = core.push(frame(i * 55), i * 33_333_333)
        if i >= 3:
            assert packet.events.shape[1] == 5
            assert (packet.events[:, 2] <= packet.end_ns).all()
            assert packet.events.shape[0] > 0


def test_recovered_checkpoint_crop_policy():
    directory = os.environ.get("FLAVR_TEST_WEIGHTS")
    if directory is None:
        pytest.skip("Set FLAVR_TEST_WEIGHTS to enable the pretrained integration tests")
    model = FLAVR(Path(directory) / "FLAVR_2x.pth", 2, spatial_policy="crop")
    frames = tuple(torch.rand((3, 17, 19)) for _ in range(4))
    model.warmup(17, 19, passes=1)
    assert all(output.shape == (3, 17, 19) for output in model(frames))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_matches_cpu_and_download():
    cpu, gpu = V2E("combined"), V2E("combined")
    rng = torch.Generator().manual_seed(3)
    for i in range(10):
        rgb = torch.randint(0, 256, (3, 12, 13), dtype=torch.uint8, generator=rng)
        a, b = cpu.feed(rgb, i * 1_000_000), gpu.feed(rgb.cuda(), i * 1_000_000)
        assert Counter(map(tuple, a.tolist())) == Counter(map(tuple, b.cpu().tolist()))
    probe = WindowProbe()
    probe.device = "cuda"
    core = Emulator(probe, V2E())
    host = []
    run_stream((Frame(frame(i * 40), i * 50, monotonic_ns()) for i in range(5)),
               core, host.append)
    assert len(host) == 2 and host[-1].events.is_pinned()


@pytest.mark.skipif(not torch.cuda.is_available() or not os.environ.get("FLAVR_TEST_WEIGHTS"),
                    reason="CUDA and recovered FLAVR weights required")
def test_flavr_cpu_gpu_outputs_match():
    checkpoint = Path(os.environ["FLAVR_TEST_WEIGHTS"]) / "FLAVR_2x.pth"
    cpu_model, gpu_model = FLAVR(checkpoint, 2, "cpu"), FLAVR(checkpoint, 2, "cuda")
    generator = torch.Generator().manual_seed(11)
    frames = tuple(torch.rand((3, 17, 19), generator=generator) for _ in range(4))
    cpu_model.warmup(17, 19, passes=1)
    gpu_model.warmup(17, 19, passes=1)
    cpu_output = cpu_model(frames)
    gpu_output = gpu_model(tuple(frame.cuda() for frame in frames))
    for expected, actual in zip(cpu_output, gpu_output):
        torch.testing.assert_close(expected, actual.cpu(), rtol=2e-4, atol=2e-4)
