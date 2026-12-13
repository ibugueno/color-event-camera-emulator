#!/usr/bin/env python3
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import gdown

from color_event_camera_emulator.interpolation.checkpoints import CHECKPOINTS, digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("factor", type=int, choices=CHECKPOINTS, nargs="+")
    parser.add_argument("--output", type=Path, default=Path("weights"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for factor in args.factor:
        model_id, checksum = CHECKPOINTS[factor]
        destination = args.output / f"FLAVR_{factor}x.pth"
        if destination.exists() and digest(destination) == checksum:
            continue
        with TemporaryDirectory(dir=args.output) as work:
            temporary = Path(work) / destination.name
            if not gdown.download(id=model_id, output=str(temporary)) or digest(temporary) != checksum:
                raise RuntimeError(f"Failed to verify {destination.name} against the recovered weights")
            temporary.replace(destination)


if __name__ == "__main__":
    main()
