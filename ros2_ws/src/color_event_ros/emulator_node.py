#!/usr/bin/env python3
"""ROS 2 node for timestamped RGB Image input and packed event output."""
from array import array
from dataclasses import asdict
import json
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import monotonic_ns, time_ns
from types import SimpleNamespace

from builtin_interfaces.msg import Time
from color_event_interfaces.msg import EventPacket
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
import torch

from color_event_camera_emulator.cli import make_emulator
from color_event_camera_emulator.stream import Frame, StreamStats, run_stream


def stamp(ns):
    sec, nanosec = divmod(ns, 1_000_000_000)
    return Time(sec=sec, nanosec=nanosec)


class EmulatorNode(Node):
    def __init__(self):
        super().__init__("color_event_emulator")
        defaults = {
            "weights": "", "factor": 4, "mode": "color",
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "spatial_policy": "pad", "cudnn_benchmark": False, "sync": False,
            "camera_device": "", "camera_width": 0, "camera_height": 0, "camera_fps": 0.0,
            "image_topic": "/camera/image_raw", "camera_info_topic": "/camera/camera_info",
            "mono_topic": "/event_camera/events", "color_topic": "/event_camera/color/events",
            "red_topic": "/event_camera/color/red", "green_topic": "/event_camera/color/green",
            "blue_topic": "/event_camera/color/blue", "diagnostics_topic": "/event_camera/diagnostics",
            "frame_id": "", "color_layout": "combined", "qos_depth": 4,
            "input_reliable": False, "output_reliable": True, "frame_capacity": 4,
            "packet_capacity": 2, "max_events": 2_000_000, "packet_events": 50_000,
            "stall_seconds": 30.0, "publish_delay_ms": 0.0, "sensor_config": "",
        }
        p = {key: self.declare_parameter(key, value).value for key, value in defaults.items()}
        if (not p["weights"] or p["color_layout"] not in ("combined", "separate")
                or p["spatial_policy"] not in ("pad", "crop")
                or min(p["packet_events"], p["frame_capacity"], p["qos_depth"]) < 1
                or min(p["camera_width"], p["camera_height"], p["camera_fps"]) < 0):
            raise ValueError("Set weights and use valid buffer capacities and a supported color_layout")
        self.parameters = p
        self.incoming = Queue(p["frame_capacity"])
        self.stop = Event()
        self.ingress_drops = 0
        self.pending_discontinuity = False
        self.last_ingress_time = None
        self.camera_info = None
        self.failure = None
        self.stats = StreamStats()
        self.camera_worker = None
        self.core = make_emulator(SimpleNamespace(
            weights=Path(p["weights"]), factor=p["factor"], device=p["device"],
            spatial_policy=p["spatial_policy"], cudnn_benchmark=p["cudnn_benchmark"], sync=p["sync"],
            mode=p["mode"], max_events=p["max_events"], event_backend="tensor", v2e_options=None,
            sensor_config=Path(p["sensor_config"]) if p["sensor_config"] else None,
        ))
        input_qos = self.qos(p["input_reliable"])
        output_qos = self.qos(p["output_reliable"])
        if p["camera_device"]:
            self.camera_worker = Thread(target=self.capture_camera, daemon=True,
                                         name="usb-camera")
            self.camera_worker.start()
        else:
            self.create_subscription(Image, p["image_topic"], self.on_image, input_qos)
        if p["camera_info_topic"]:
            self.create_subscription(CameraInfo, p["camera_info_topic"], self.on_info, input_qos)
        self.outputs = {}
        if p["mode"] in ("mono", "combined"):
            self.outputs[3] = self.create_publisher(EventPacket, p["mono_topic"], output_qos)
        if p["mode"] in ("color", "combined"):
            if p["color_layout"] == "combined":
                self.outputs[-1] = self.create_publisher(EventPacket, p["color_topic"], output_qos)
            else:
                for channel, color in enumerate(("red", "green", "blue")):
                    self.outputs[channel] = self.create_publisher(EventPacket, p[f"{color}_topic"], output_qos)
        self.diagnostics = self.create_publisher(String, p["diagnostics_topic"], 1)
        self.create_timer(1.0, self.report)
        self.worker = Thread(target=self.run, daemon=True)
        self.worker.start()

    def qos(self, reliable):
        reliability = ReliabilityPolicy.RELIABLE if reliable else ReliabilityPolicy.BEST_EFFORT
        return QoSProfile(depth=self.parameters["qos_depth"], reliability=reliability)

    def on_info(self, msg):
        self.camera_info = msg

    def enqueue(self, image, ns, received):
        if ns < 0 or self.last_ingress_time is not None and ns <= self.last_ingress_time:
            self.ingress_drops += 1
            self.pending_discontinuity = True
            return
        self.last_ingress_time = ns
        if self.incoming.full():
            self.ingress_drops += 1
            self.pending_discontinuity = True
            return
        try:
            self.incoming.put_nowait(Frame(image, ns, received,
                                           discontinuity=self.pending_discontinuity))
        except Full:
            self.ingress_drops += 1
            self.pending_discontinuity = True
        else:
            self.pending_discontinuity = False

    def on_image(self, msg):
        received = monotonic_ns()
        ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        if (msg.encoding not in ("rgb8", "bgr8") or msg.width < 1 or msg.height < 1
                or msg.step < msg.width * 3 or len(msg.data) != msg.height * msg.step
                or ns < 0 or self.last_ingress_time is not None and ns <= self.last_ingress_time):
            self.ingress_drops += 1
            self.pending_discontinuity = True
            return
        image = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
        image = image[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
        if msg.encoding == "bgr8":
            image = image[..., ::-1]
        self.enqueue(torch.from_numpy(image.copy()), ns, received)

    def capture_camera(self):
        value = str(self.parameters["camera_device"])
        source = int(value) if value.isdecimal() else value
        backend = cv2.CAP_V4L2 if isinstance(source, int) else cv2.CAP_ANY
        capture = cv2.VideoCapture(source, backend)
        try:
            if not capture.isOpened():
                raise OSError(f"Could not open USB camera {value}")
            for setting, prop in ((self.parameters["camera_width"], cv2.CAP_PROP_FRAME_WIDTH),
                                  (self.parameters["camera_height"], cv2.CAP_PROP_FRAME_HEIGHT),
                                  (self.parameters["camera_fps"], cv2.CAP_PROP_FPS)):
                if setting:
                    capture.set(prop, setting)
            while not self.stop.is_set():
                ok, bgr = capture.read()
                received = monotonic_ns()
                if not ok:
                    raise OSError(f"USB camera {value} stopped delivering frames")
                width = self.parameters["camera_width"] or bgr.shape[1]
                height = self.parameters["camera_height"] or bgr.shape[0]
                if bgr.shape[1] != width or bgr.shape[0] != height:
                    bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                self.enqueue(torch.from_numpy(rgb.copy()), time_ns(), received)
        except Exception as exc:
            self.failure = exc
            self.stop.set()
        finally:
            capture.release()

    def frames(self):
        while not self.stop.is_set():
            try:
                yield self.incoming.get(timeout=0.1)
            except Empty:
                continue

    def run(self):
        try:
            run_stream(self.frames(), self.core, self.publish, stats=self.stats,
                       frame_capacity=self.parameters["frame_capacity"],
                       packet_capacity=self.parameters["packet_capacity"],
                       stall_seconds=self.parameters["stall_seconds"],
                       publish_delay_ns=round(self.parameters["publish_delay_ms"] * 1e6))
        except Exception as exc:
            self.failure = exc
            self.stop.set()

    def publish(self, packet):
        if self.stop.is_set():
            return
        rows = packet.events.numpy()
        info = self.camera_info
        frame_id = self.parameters["frame_id"] or (info.header.frame_id if info is not None else "")
        for channel, publisher in self.outputs.items():
            selected = rows[rows[:, 4] < 3] if channel == -1 else rows[rows[:, 4] == channel]
            limit = self.parameters["packet_events"]
            for offset in range(0, len(selected), limit):
                block = selected[offset:offset + limit]
                msg = EventPacket()
                msg.header.stamp = stamp(packet.end_ns)
                msg.header.frame_id = frame_id
                msg.interval_start = stamp(packet.start_ns)
                msg.context_stamp = stamp(packet.context_ns)
                msg.publication_stamp = self.get_clock().now().to_msg()
                msg.width, msg.height, msg.event_count = packet.width, packet.height, len(block)
                msg.data = array("B", block.astype("<i8", copy=False).tobytes())
                publisher.publish(msg)

    def report(self):
        stats = asdict(self.stats)
        stats.update(ros_ingress_drops=self.ingress_drops, ros_ingress_depth=self.incoming.qsize(),
                     failure=str(self.failure) if self.failure else None)
        self.diagnostics.publish(String(data=json.dumps(stats)))
        if self.failure:
            raise RuntimeError("Emulator stream failed") from self.failure


def main():
    rclpy.init()
    node = None
    try:
        node = EmulatorNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.stop.set()
            if node.camera_worker is not None:
                node.camera_worker.join(timeout=2)
            node.worker.join(timeout=2)
            if not node.worker.is_alive():
                node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
