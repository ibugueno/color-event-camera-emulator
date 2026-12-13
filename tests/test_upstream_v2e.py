"""Deterministic regression against the unmodified upstream v2e event loop."""

from collections import Counter
import os

import pytest
import torch

from color_event_camera_emulator.event_generation.reference import ReferenceV2E
from color_event_camera_emulator.event_generation.sensor import V2E


@pytest.mark.skipif(not os.environ.get("CHECK_UPSTREAM_V2E"), reason="External v2e checkout required")
@pytest.mark.parametrize("mode", ("mono", "color", "combined"))
def test_matches_upstream_v2e(mode):
    generator = torch.Generator().manual_seed(2707)
    reference, tensor = ReferenceV2E(mode), V2E(mode)
    for timestamp in (0, 32_000_000, 70_000_000, 100_000_000, 131_000_000):
        frame = torch.randint(0, 256, (3, 19, 13), dtype=torch.uint8, generator=generator)
        expected, actual = reference.feed(frame, timestamp), tensor.feed(frame, timestamp)
        expected_values, actual_values = expected.tolist(), actual.tolist()

        def spatial(rows):
            return Counter((x, y, p, c) for x, y, _, p, c in rows)

        assert spatial(expected_values) == spatial(actual_values)
        expected_values.sort(key=lambda row: (row[:2], row[3:], row[2]))
        actual_values.sort(key=lambda row: (row[:2], row[3:], row[2]))
        assert max((abs(a[2] - b[2]) for a, b in zip(expected_values, actual_values)), default=0) <= 30
