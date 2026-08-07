import argparse
import shutil
from pathlib import Path

import numpy as np
import zarr
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore


BAG_ROOT = Path("/media/cartin/T7 Shield/maniflow_dataset")

RGB_TOPIC = "/zed/zed_node/rgb/color/rect/image"
DEPTH_TOPIC = "/zed/zed_node/depth/depth_registered"
CAMERA_INFO_TOPIC = "/zed/zed_node/depth/camera_info"

R1_TOPIC = "/robot1/joint_states"
R2_TOPIC = "/robot2/joint_states"
G1_TOPIC = "/gripper1/joint_states"
G2_TOPIC = "/gripper2/joint_states"

NUM_POINTS = 4096

Z_MIN_M = 0.40
Z_MAX_M = 0.70

Y_MIN_M = -0.245
Y_MAX_M = 0.255

MAX_SYNC_NS = 100_000_000  # 0.1 seconds

typestore = get_typestore(Stores.ROS2_HUMBLE)

ARM_SUFFIXES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]


def decode_rgb(msg):
    raw = np.asarray(msg.data, dtype=np.uint8)

    rows = raw.reshape(msg.height, msg.step)
    bgra = rows[:, : msg.width * 4].reshape(
        msg.height,
        msg.width,
        4,
    )

    # BGRA -> RGB
    rgb = bgra[:, :, [2, 1, 0]]

    return np.ascontiguousarray(rgb)


def decode_depth(msg):
    raw_bytes = np.asarray(
        msg.data,
        dtype=np.uint8,
    ).tobytes()

    dtype = ">f4" if msg.is_bigendian else "<f4"
    values_per_row = msg.step // 4

    depth = np.frombuffer(
        raw_bytes,
        dtype=dtype,
    ).reshape(msg.height, values_per_row)

    return depth[:, : msg.width].astype(np.float32)


def extract_arm(msg, robot_name):
    positions = {
        name: float(position)
        for name, position in zip(msg.name, msg.position)
    }

    ordered = []

    for suffix in ARM_SUFFIXES:
        full_name = f"{robot_name}_{suffix}"

        if full_name not in positions:
            raise KeyError(
                f"Joint {full_name} was not found. "
                f"Available names: {list(msg.name)}"
            )

        ordered.append(positions[full_name])

    return np.asarray(ordered, dtype=np.float32)


def extract_gripper(msg):
    if len(msg.position) == 0:
        raise ValueError("Gripper message contains no position.")

    return np.float32(msg.position[0])


def make_point_cloud(depth, rgb, camera_matrix, rng):
    fx = camera_matrix[0, 0]
    fy = camera_matrix[1, 1]
    cx = camera_matrix[0, 2]
    cy = camera_matrix[1, 2]

    valid_depth = (
        np.isfinite(depth)
        & (depth >= Z_MIN_M)
        & (depth <= Z_MAX_M)
    )

    rows, cols = np.nonzero(valid_depth)

    if len(rows) == 0:
        return None

    # Apply the workspace Y crop before random sampling.
    z_all = depth[rows, cols]

    y_all = (
        rows.astype(np.float32) - cy
    ) * z_all / fy

    valid_workspace = (
        (y_all >= Y_MIN_M)
        & (y_all <= Y_MAX_M)
    )

    rows = rows[valid_workspace]
    cols = cols[valid_workspace]

    if len(rows) == 0:
        return None

    replace = len(rows) < NUM_POINTS

    selected = rng.choice(
        len(rows),
        size=NUM_POINTS,
        replace=replace,
    )

    v = rows[selected]
    u = cols[selected]
    z = depth[v, u]

    x = (u.astype(np.float32) - cx) * z / fx
    y = (v.astype(np.float32) - cy) * z / fy

    xyz = np.stack(
        [x, y, z],
        axis=1,
    ).astype(np.float32)

    colors = (
        rgb[v, u].astype(np.float32) / 255.0
    )

    return np.concatenate(
        [xyz, colors],
        axis=1,
    ).astype(np.float32)


def append_zarr(array, values):
    old_size = array.shape[0]
    new_size = old_size + values.shape[0]

    array.resize(
        (new_size,) + array.shape[1:]
    )

    array[old_size:new_size] = values


def read_episode(bag_path, rng):
    latest = {
        DEPTH_TOPIC: None,
        R1_TOPIC: None,
        R2_TOPIC: None,
        G1_TOPIC: None,
        G2_TOPIC: None,
    }

    latest_time = {
        topic: None
        for topic in latest
    }

    camera_matrix = None
    point_clouds = []
    joint_states = []
    timestamp_ns = []

    with Reader(bag_path) as reader:
        for connection, timestamp, rawdata in reader.messages():
            topic = connection.topic

            relevant_topics = {
                RGB_TOPIC,
                DEPTH_TOPIC,
                CAMERA_INFO_TOPIC,
                R1_TOPIC,
                R2_TOPIC,
                G1_TOPIC,
                G2_TOPIC,
            }

            if topic not in relevant_topics:
                continue

            msg = typestore.deserialize_cdr(
                rawdata,
                connection.msgtype,
            )

            if topic == CAMERA_INFO_TOPIC:
                camera_matrix = np.asarray(
                    msg.k,
                    dtype=np.float32,
                ).reshape(3, 3)

                continue

            if topic in latest:
                latest[topic] = msg
                latest_time[topic] = timestamp
                continue

            if topic != RGB_TOPIC:
                continue

            if camera_matrix is None:
                continue

            if any(value is None for value in latest.values()):
                continue

            # Do not combine very old depth/joint data
            too_old = any(
                timestamp - latest_time[name] > MAX_SYNC_NS
                for name in latest
            )

            if too_old:
                continue

            rgb = decode_rgb(msg)
            depth = decode_depth(latest[DEPTH_TOPIC])

            point_cloud = make_point_cloud(
                depth,
                rgb,
                camera_matrix,
                rng,
            )

            if point_cloud is None:
                continue

            robot1 = extract_arm(
                latest[R1_TOPIC],
                "robot1",
            )

            robot2 = extract_arm(
                latest[R2_TOPIC],
                "robot2",
            )

            gripper1 = extract_gripper(
                latest[G1_TOPIC]
            )

            gripper2 = extract_gripper(
                latest[G2_TOPIC]
            )

            # Assumption:
            # robot1 = left arm, robot2 = right arm
            joint_state = np.concatenate(
                [
                    robot1,
                    [gripper1],
                    robot2,
                    [gripper2],
                ]
            ).astype(np.float32)

            point_clouds.append(point_cloud)
            joint_states.append(joint_state)
            timestamp_ns.append(int(timestamp))

    if len(joint_states) < 2:
        return None

    point_clouds = np.asarray(
        point_clouds[:-1],
        dtype=np.float32,
    )

    states = np.asarray(
        joint_states[:-1],
        dtype=np.float32,
    )

    # The next measured joint state is used as the target action.
    actions = np.asarray(
        joint_states[1:],
        dtype=np.float32,
    )

    timestamp_ns = np.asarray(
        timestamp_ns[:-1],
        dtype=np.int64,
    )

    return point_clouds, states, actions, timestamp_ns


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--max-bags",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    bag_dirs = sorted(
        path
        for path in BAG_ROOT.iterdir()
        if path.is_dir()
        and (path / "metadata.yaml").exists()
    )

    if args.max_bags is not None:
        bag_dirs = bag_dirs[: args.max_bags]

    print("Bags found:", len(bag_dirs))

    if not bag_dirs:
        raise RuntimeError("No bag folders were found.")

    if args.output.exists():
        shutil.rmtree(args.output)

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    root = zarr.open_group(
        str(args.output),
        mode="w",
    )

    data_group = root.create_group("data")
    meta_group = root.create_group("meta")

    compressor = zarr.Blosc(
        cname="zstd",
        clevel=3,
        shuffle=1,
    )

    point_cloud_zarr = data_group.create_dataset(
        "point_cloud",
        shape=(0, NUM_POINTS, 6),
        chunks=(32, NUM_POINTS, 6),
        dtype="float32",
        compressor=compressor,
    )

    state_zarr = data_group.create_dataset(
        "state",
        shape=(0, 14),
        chunks=(256, 14),
        dtype="float32",
        compressor=compressor,
    )

    action_zarr = data_group.create_dataset(
        "action",
        shape=(0, 14),
        chunks=(256, 14),
        dtype="float32",
        compressor=compressor,
    )

    rng = np.random.default_rng(0)

    episode_ends = []
    episode_bag_names = []
    all_timestamp_ns = []
    total_frames = 0

    for episode_index, bag_path in enumerate(
        bag_dirs,
        start=1,
    ):
        print(
            f"Processing {episode_index}/{len(bag_dirs)}: "
            f"{bag_path.name}"
        )

        result = read_episode(
            bag_path,
            rng,
        )

        if result is None:
            print("  Skipped: fewer than two synchronized frames")
            continue

        point_clouds, states, actions, timestamp_ns = result

        append_zarr(
            point_cloud_zarr,
            point_clouds,
        )

        append_zarr(
            state_zarr,
            states,
        )

        append_zarr(
            action_zarr,
            actions,
        )

        all_timestamp_ns.append(timestamp_ns)

        total_frames += len(states)
        episode_ends.append(total_frames)
        episode_bag_names.append(bag_path.name)

        print(
            f"  Added {len(states)} frames; "
            f"total = {total_frames}"
        )

    if not episode_ends:
        raise RuntimeError(
            "No valid episodes were converted."
        )

    meta_group.create_dataset(
        "episode_ends",
        data=np.asarray(
            episode_ends,
            dtype=np.int64,
        ),
        dtype="int64",
        compressor=compressor,
    )

    meta_group.create_dataset(
        "timestamp_ns",
        data=np.concatenate(all_timestamp_ns).astype(np.int64),
        dtype="int64",
        compressor=compressor,
    )

    meta_group.attrs["episode_bag_names"] = episode_bag_names

    print()
    print("Conversion complete")
    print("Output:", args.output)
    print("Episodes:", len(episode_ends))
    print("Frames:", total_frames)
    print("point_cloud:", point_cloud_zarr.shape)
    print("state:", state_zarr.shape)
    print("action:", action_zarr.shape)


if __name__ == "__main__":
    main()

