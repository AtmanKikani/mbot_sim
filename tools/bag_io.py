"""Read a rosbag2 bag into {topic: [(receive_time_s, msg), ...]} (read-only)."""
from pathlib import Path
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


def read_bag(path, topics=None):
    path = Path(path)
    sid = "mcap" if list(path.glob("*.mcap")) else "sqlite3"
    # Open the data file itself: avoids metadata.yaml version differences
    uri = str(next(path.glob("*.mcap"))) if sid == "mcap" else str(path)
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=uri, storage_id=sid), rosbag2_py.ConverterOptions("cdr", "cdr"))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    want = set(topics or types) & set(types)
    cls, out = {}, {t: [] for t in want}
    while r.has_next():
        name, data, t = r.read_next()
        if name not in want:
            continue
        if name not in cls:
            try:
                cls[name] = get_message(types[name])
            except (ModuleNotFoundError, AttributeError, ValueError):
                want.discard(name); out.pop(name); print(f"[bag] skipping {name}: {types[name]} not built"); continue
        out[name].append((t * 1e-9, deserialize_message(data, cls[name])))
    return out
