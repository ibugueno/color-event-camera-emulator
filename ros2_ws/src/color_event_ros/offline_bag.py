#!/usr/bin/env python3
"""Convert a ROS 2 RGB bag into a bag containing RGB and emulated events."""

from argparse import ArgumentParser
from array import array
import json
from pathlib import Path
import shutil

import numpy as np
import rosbag2_py
from builtin_interfaces.msg import Time
from color_event_interfaces.msg import EventPacket
from color_event_camera_emulator.cli import add_model_args, make_emulator
from rclpy.serialization import deserialize_message, serialize_message
from rosbag2_py import ConverterOptions, StorageOptions, TopicMetadata
from sensor_msgs.msg import Image
import torch


EVENT_TYPE = "color_event_interfaces/msg/EventPacket"


def stamp(ns):
    sec, nanosec = divmod(int(ns), 1_000_000_000)
    return Time(sec=sec, nanosec=nanosec)


def image_tensor(message):
    if message.encoding not in ("rgb8", "bgr8"):
        raise ValueError(f"{message.encoding!r} is unsupported; expected rgb8 or bgr8")
    if (message.width < 1 or message.height < 1
            or message.step < message.width * 3
            or len(message.data) != message.height * message.step):
        raise ValueError("Image message has invalid dimensions, step, or data length")
    image = np.frombuffer(message.data, dtype=np.uint8).reshape(message.height, message.step)
    image = image[:, :message.width * 3].reshape(message.height, message.width, 3)
    if message.encoding == "bgr8":
        image = image[..., ::-1]
    return torch.from_numpy(image.copy())


def message_timestamp(message, bag_timestamp):
    header = message.header.stamp
    timestamp = header.sec * 1_000_000_000 + header.nanosec
    return timestamp if timestamp > 0 else int(bag_timestamp)


def event_topics(mode, color_layout):
    topics = []
    if mode in ("mono", "combined"):
        topics.append((3, "/event_camera/events"))
    if mode in ("color", "combined"):
        if color_layout == "combined":
            topics.append((-1, "/event_camera/color/events"))
        else:
            topics.extend((channel, f"/event_camera/color/{name}")
                          for channel, name in enumerate(("red", "green", "blue")))
    return topics


def write_packet(writer, packet, topics, frame_id, publication_ns, packet_events):
    packet = packet.download()
    packet.wait()
    rows = packet.events.numpy()
    messages = events = 0
    for channel, topic in topics:
        selected = rows[rows[:, 4] < 3] if channel == -1 else rows[rows[:, 4] == channel]
        for offset in range(0, len(selected), packet_events):
            block = selected[offset:offset + packet_events]
            message = EventPacket()
            message.header.stamp = stamp(packet.end_ns)
            message.header.frame_id = frame_id
            message.interval_start = stamp(packet.start_ns)
            message.context_stamp = stamp(packet.context_ns)
            message.publication_stamp = stamp(publication_ns)
            message.width = packet.width
            message.height = packet.height
            message.event_count = len(block)
            message.data = array("B", block.astype("<i8", copy=False).tobytes())
            writer.write(topic, serialize_message(message), int(publication_ns))
            messages += 1
            events += len(block)
    return messages, events


def metadata(name):
    return TopicMetadata(0, name, EVENT_TYPE, "cdr", [])


def convert(args):
    input_path = args.input.resolve()
    output_path = args.output.resolve()
    if not input_path.is_dir():
        raise ValueError(f"Input bag directory does not exist: {input_path}")
    if input_path == output_path:
        raise ValueError("Input and output bags must be different directories")
    if output_path.exists():
        if not args.overwrite:
            raise ValueError(f"Output already exists; pass --overwrite: {output_path}")
        shutil.rmtree(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    topics = event_topics(args.mode, args.color_layout)
    generated_names = {topic for _, topic in topics}

    reader = rosbag2_py.SequentialReader()
    reader.open(StorageOptions(uri=str(input_path), storage_id=args.storage_id),
                ConverterOptions("", ""))
    source_topics = reader.get_all_topics_and_types()
    image_metadata = next((topic for topic in source_topics
                           if topic.name == args.image_topic), None)
    if image_metadata is None:
        raise ValueError(f"Image topic not found: {args.image_topic}")
    if image_metadata.type != "sensor_msgs/msg/Image":
        raise ValueError(f"{args.image_topic} has type {image_metadata.type}, expected sensor_msgs/msg/Image")

    writer = rosbag2_py.SequentialWriter()
    writer.open(StorageOptions(uri=str(output_path), storage_id=args.storage_id),
                ConverterOptions("", ""))
    for topic in source_topics:
        if topic.name not in generated_names:
            writer.create_topic(topic)
    for _, topic in topics:
        writer.create_topic(metadata(topic))

    emulator = make_emulator(args)
    frames = 0
    packets = 0
    events = 0
    last_timestamp = None
    previous_timestamp = None
    last_frame = None
    last_frame_id = ""
    last_write_ns = 0
    try:
        while reader.has_next():
            topic, raw, bag_timestamp = reader.read_next()
            if topic in generated_names:
                continue
            if topic != args.image_topic:
                writer.write(topic, raw, bag_timestamp)
                last_write_ns = max(last_write_ns, int(bag_timestamp))
                continue

            message = deserialize_message(raw, Image)
            timestamp = message_timestamp(message, bag_timestamp)
            if last_timestamp is not None and timestamp <= last_timestamp:
                raise ValueError("Image timestamps must be strictly increasing; "
                                 f"frame {frames} has {timestamp} after {last_timestamp}")
            writer.write(topic, raw, bag_timestamp)
            last_write_ns = max(last_write_ns, int(bag_timestamp))
            frame = image_tensor(message)
            packet = emulator.push(frame, timestamp)
            frames += 1
            previous_timestamp, last_timestamp = last_timestamp, timestamp
            last_frame, last_frame_id = frame, message.header.frame_id
            if packet is not None:
                publication_ns = last_write_ns
                message_count, event_count = write_packet(
                    writer, packet, topics, last_frame_id, publication_ns, args.packet_events)
                packets += message_count
                events += event_count

        flushed = False
        if last_frame is not None and previous_timestamp is not None:
            delta = last_timestamp - previous_timestamp
            if delta <= 0:
                raise ValueError("Cannot flush the final interval without a positive timestamp gap")
            packet = emulator.push(last_frame, last_timestamp + delta)
            if packet is not None:
                publication_ns = max(last_write_ns, last_timestamp)
                message_count, event_count = write_packet(
                    writer, packet, topics, last_frame_id, publication_ns, args.packet_events)
                packets += message_count
                events += event_count
                flushed = bool(event_count)
    finally:
        writer.close()
    return {
        "input": str(input_path),
        "output": str(output_path),
        "image_topic": args.image_topic,
        "mode": args.mode,
        "color_layout": args.color_layout,
        "frames": frames,
        "packets": packets,
        "events": events,
        "flushed_final_interval": flushed,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    add_model_args(parser)
    parser.add_argument("--input", type=Path, required=True, help="Input rosbag2 directory")
    parser.add_argument("--output", type=Path, required=True, help="Output rosbag2 directory")
    parser.add_argument("--image-topic", default="/camera/image_raw")
    parser.add_argument("--color-layout", choices=("combined", "separate"), default="combined")
    parser.add_argument("--packet-events", type=int, default=50_000)
    parser.add_argument("--storage-id", default="sqlite3", help="rosbag2 storage plugin (default: sqlite3)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.packet_events < 1:
        parser.error("--packet-events must be positive")
    try:
        print(json.dumps(convert(args)))
    except Exception as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
