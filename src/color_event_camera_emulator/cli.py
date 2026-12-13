"""Standalone camera and video entry point."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import monotonic_ns, time_ns

import cv2
import torch

from .event_generation.sensor import Sensor, V2E
from .interpolation.model import FLAVR
from .pipeline import Emulator
from .stream import Frame, StreamStats, run_stream


def capture(source, *, width=0, height=0, fps=0):
    """Yield RGB. Camera timestamps are software acquisition time in Unix ns."""
    live = isinstance(source, int) or (isinstance(source, str) and source.startswith("/dev/"))
    video = cv2.VideoCapture(source, cv2.CAP_V4L2 if live else cv2.CAP_ANY)
    try:
        if not video.isOpened():
            raise OSError(f"Could not open {source}")
        if live:
            for value, prop in ((width, cv2.CAP_PROP_FRAME_WIDTH),
                                (height, cv2.CAP_PROP_FRAME_HEIGHT), (fps, cv2.CAP_PROP_FPS)):
                if value:
                    video.set(prop, value)
        index = 0
        while True:
            ok, bgr = video.read()
            received = monotonic_ns()
            if not ok:
                if live:
                    raise OSError(f"Camera {source} disconnected or stopped delivering frames")
                return
            if live:
                timestamp = time_ns()
            elif fps:
                timestamp = round(index * 1e9 / fps)
            else:
                timestamp = round(video.get(cv2.CAP_PROP_POS_MSEC) * 1e6)
            if width or height:
                target = (width or bgr.shape[1], height or bgr.shape[0])
                if bgr.shape[1] != target[0] or bgr.shape[0] != target[1]:
                    bgr = cv2.resize(bgr, target, interpolation=cv2.INTER_AREA)
            yield Frame(torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), timestamp, received)
            index += 1
    finally:
        video.release()


def add_model_args(parser):
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--factor", type=int, choices=(2, 4, 8), default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--spatial-policy", choices=("pad", "crop"), default="pad",
                        help="Pad to a multiple of eight, or crop and restore borders")
    parser.add_argument("--cudnn-benchmark", action="store_true",
                        help="Autotune cuDNN algorithms (faster, but uses more GPU memory)")
    parser.add_argument("--sync", action="store_true",
                        help="Synchronize after each FLAVR call (accurate host timing, lower overlap)")
    parser.add_argument("--mode", choices=("mono", "color", "combined"), default="color")
    parser.add_argument("--event-backend", choices=("tensor", "reference"), default="tensor")
    parser.add_argument("--v2e-options", type=Path, help="Additional upstream v2e options for the reference backend")
    parser.add_argument("--max-events", type=int, default=2_000_000)
    parser.add_argument("--sensor-config", type=Path, help="JSON mapping of red, green, blue and mono to Sensor keyword arguments")


def make_emulator(args):
    if getattr(args, "cudnn_benchmark", False):
        torch.backends.cudnn.benchmark = True
    config = json.loads(args.sensor_config.read_text()) if args.sensor_config else {}
    channels = {"red": 0, "green": 1, "blue": 2, "mono": 3}
    sensors = {channels[channel]: Sensor(**values) for channel, values in config.items()}
    if args.event_backend == "reference":
        from .event_generation.reference import ReferenceV2E

        options = json.loads(args.v2e_options.read_text()) if args.v2e_options else {}
        generator = ReferenceV2E(args.mode, sensors, options, args.max_events)
    elif args.v2e_options:
        raise ValueError("--v2e-options requires the reference event backend")
    else:
        generator = V2E(args.mode, sensors=sensors, max_events=args.max_events)
    return Emulator(FLAVR(args.weights, args.factor, args.device,
                          spatial_policy=getattr(args, "spatial_policy", "pad"),
                          synchronize=getattr(args, "sync", False)), generator)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_args(parser)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--camera", type=str, help="V4L2 index (e.g. 2) or /dev/v4l/by-id path")
    group.add_argument("--video")
    parser.add_argument("--output", type=Path, required=True, help="Packed little-endian int64 events")
    parser.add_argument("--width", type=int, default=0)
    parser.add_argument("--height", type=int, default=0)
    parser.add_argument("--fps", type=float, default=0, help="Capture request, or override video timestamps with a fixed rate")
    parser.add_argument("--frame-capacity", type=int, default=4)
    parser.add_argument("--packet-capacity", type=int, default=2)
    parser.add_argument("--overflow", choices=("block", "abort"), default="block")
    parser.add_argument("--stall-seconds", type=float, default=30)
    parser.add_argument("--publish-delay-ms", type=float, default=0)
    args = parser.parse_args()
    if min(args.width, args.height, args.fps, args.publish_delay_ms) < 0:
        parser.error("Dimensions, rate and publication delay must be nonnegative")
    camera = int(args.camera) if args.camera and args.camera.isdecimal() else args.camera
    emulator = make_emulator(args)
    stats = StreamStats()
    try:
        with args.output.open("wb") as output:
            run_stream(capture(args.video if args.video else camera, width=args.width,
                               height=args.height, fps=args.fps), emulator,
                       lambda packet: packet.events.numpy().astype("<i8", copy=False).tofile(output),
                       frame_capacity=args.frame_capacity, packet_capacity=args.packet_capacity,
                       overflow=args.overflow, stall_seconds=args.stall_seconds,
                       publish_delay_ns=round(args.publish_delay_ms * 1e6), stats=stats)
    except KeyboardInterrupt:
        pass
    finally:
        print(json.dumps(asdict(stats)))


if __name__ == "__main__":
    main()
