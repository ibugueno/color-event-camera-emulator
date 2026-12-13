<div align="center">

# A Color Event-Based Camera Emulator for Robot Vision

**RGB video → FLAVR interpolation → timestamped mono or color events**

[![Paper: ROBOVIS 2024](https://img.shields.io/badge/paper-ROBOVIS%202024-6f42c1)](https://doi.org/10.1007/978-3-031-59057-3_24)
[![Python 3.10–3.12](https://img.shields.io/badge/python-3.10--3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![ROS 2 Jazzy](https://img.shields.io/badge/ROS%202-Jazzy-22314E?logo=ros&logoColor=white)](https://docs.ros.org/en/jazzy/)
[![MIT license](https://img.shields.io/badge/license-MIT-2ea44f)](LICENSE)

</div>

> A compact reference implementation of the ROBOVIS 2024 color event-camera
> emulator, with a reusable Python API, a command-line interface, and ROS 2
> integration for live cameras and offline rosbag2 conversion.

## ✨ Highlights

| Capability | What it provides |
| --- | --- |
| **FLAVR interpolation** | Persistent 2×, 4×, and 8× frame interpolation with explicit spatial and synchronization policies. |
| **Event generation** | Deterministic mono, RGB, or combined streams with packed int64 output. |
| **Streaming API** | Bounded queues, timestamp validation, discontinuity handling, and asynchronous GPU downloads. |
| **ROS 2** | `sensor_msgs/Image` or USB/V4L2 input, `EventPacket` output, diagnostics, and offline rosbag2 conversion. |

## 🚀 Install

```bash
python -m pip install ".[dev]"
python scripts/download_weights.py 2 4 8
```

The FLAVR checkpoints are downloaded separately and verified by SHA-256. They
are intentionally not committed to this repository.

## 🎬 Python quick start

```bash
color-event-emulator \
  --device cpu \
  --mode color \
  --factor 2 \
  --weights weights/FLAVR_2x.pth \
  --video recording.mp4 \
  --output events.raw
```

The Python API accepts RGB `uint8` HWC tensors. See
`src/color_event_camera_emulator/pipeline.py` for the streaming API.

Each packed output row is a little-endian int64 tuple:

```text
(x, y, timestamp_ns, polarity, channel)
```

Channels `0/1/2` represent red/green/blue and channel `3` represents mono.

## 🤖 ROS 2

The `ros2_ws` workspace contains the event message definition and emulator
node. Build it in a ROS 2 Jazzy environment:

```bash
python -m pip install .
source /opt/ros/jazzy/setup.bash
cd ros2_ws
colcon build --symlink-install
source install/setup.bash
```

Run from an RGB topic:

```bash
ros2 run color_event_ros emulator_node --ros-args \
  -p weights:=/path/to/FLAVR_4x.pth \
  -p image_topic:=/camera/image_raw \
  -p device:=cuda \
  -p mode:=color
```

The node can also open a USB/V4L2 camera directly with `camera_device` and
publishes diagnostics on `/event_camera/diagnostics`.

### Offline rosbag2

Convert an RGB bag without replaying it in wall-clock time:

```bash
ros2 run color_event_ros offline_bag \
  --input /data/input_bag \
  --output /data/output_bag \
  --image-topic /camera/image_raw \
  --weights /path/to/FLAVR_4x.pth \
  --device cuda \
  --mode color \
  --overwrite
```

The output preserves the RGB topic and adds `/event_camera/color/events`.
Use `--mode mono` for `/event_camera/events`, `--mode combined` for both, or
`--color-layout separate` for red/green/blue topics.

## 📦 Repository layout

```text
src/                 Core Python package
ros2_ws/             ROS 2 interfaces and nodes
tests/               Core and optional upstream regression tests
scripts/             Checkpoint downloader
configs/             Sensor configuration examples
third_party/         Upstream license files
```

## 📄 Citation

If you use this implementation, please cite:

```bibtex
@inproceedings{bugueno2024color,
  title     = {A Color Event-Based Camera Emulator for Robot Vision},
  author    = {Bugueno-Cordova, Ignacio and Campusano, Miguel and
               Guaman-Rivera, Robert and Verschae, Rodrigo},
  booktitle = {ROBOVIS 2024},
  year      = {2024},
  doi       = {10.1007/978-3-031-59057-3_24}
}
```

See [`CITATION.cff`](CITATION.cff) for machine-readable citation metadata.

## ⚖️ License

This project is released under the MIT License. See
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and `third_party/` for
upstream attribution and license information.
