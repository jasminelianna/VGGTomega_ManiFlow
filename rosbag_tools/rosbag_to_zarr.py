import os, glob, shutil
import numpy as np
import zarr
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore

BAG_ROOT = "/home/cartin/rosbag_ws/maniflow dataset"
OUT_ZARR = "/home/cartin/ManiFlow_Policy/ManiFlow/data/cable_disentangle.zarr"

RGB_TOPIC = "/zed/zed_node/rgb/color/rect/image"
R1_TOPIC = "/robot1/joint_states"
R2_TOPIC = "/robot2/joint_states"
G1_TOPIC = "/gripper1/joint_states"
G2_TOPIC = "/gripper2/joint_states"

typestore = get_typestore(Stores.ROS2_HUMBLE)

def img_to_numpy(msg):
    arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 4)
    arr = arr[:, :, :3]          # BGRA -> BGR
    arr = arr[:, :, ::-1]        # BGR -> RGB
    return arr

def first_scalar(x):
    if len(x) == 0:
        return 0.0
    return float(x[0])

def read_one_bag(bag_path):
    latest = {R1_TOPIC: None, R2_TOPIC: None, G1_TOPIC: None, G2_TOPIC: None}
    frames = []

    with Reader(bag_path) as reader:
        for conn, ts, raw in reader.messages():
            if conn.topic not in [RGB_TOPIC, R1_TOPIC, R2_TOPIC, G1_TOPIC, G2_TOPIC]:
                continue

            msg = typestore.deserialize_cdr(raw, conn.msgtype)

            if conn.topic in latest:
                latest[conn.topic] = msg

            elif conn.topic == RGB_TOPIC:
                if any(latest[t] is None for t in latest):
                    continue

                img = img_to_numpy(msg)

                r1 = np.array(latest[R1_TOPIC].position, dtype=np.float32)
                r2 = np.array(latest[R2_TOPIC].position, dtype=np.float32)
                g1 = np.array([first_scalar(latest[G1_TOPIC].position)], dtype=np.float32)
                g2 = np.array([first_scalar(latest[G2_TOPIC].position)], dtype=np.float32)

                joint = np.concatenate([r1, g1, r2, g2]).astype(np.float32)

                frames.append((img, joint))

    return frames

def main():
    bag_dirs = sorted([
        p for p in glob.glob(os.path.join(BAG_ROOT, "*"))
        if os.path.isdir(p) and os.path.exists(os.path.join(p, "metadata.yaml"))
    ])

    print("found bags:", len(bag_dirs))
    if len(bag_dirs) == 0:
        raise RuntimeError("No bag folders found. Check BAG_ROOT.")

    head_camera = []
    state = []
    action = []
    tcp_action = []
    episode_ends = []

    total = 0

    for i, bag in enumerate(bag_dirs):
        print(f"processing {i+1}/{len(bag_dirs)}: {bag}")
        frames = read_one_bag(bag)

        if len(frames) < 2:
            print("  skipped, not enough frames")
            continue

        # action[t] = next joint state
        for t in range(len(frames) - 1):
            img_t, joint_t = frames[t]
            _, joint_next = frames[t + 1]

            head_camera.append(img_t)
            state.append(joint_t)
            action.append(joint_next)
            tcp_action.append(joint_next)   # temporary placeholder

        total += len(frames) - 1
        episode_ends.append(total)

    head_camera = np.array(head_camera, dtype=np.uint8)
    head_camera = np.moveaxis(head_camera, -1, 1)  # NHWC -> NCHW

    state = np.array(state, dtype=np.float32)
    action = np.array(action, dtype=np.float32)
    tcp_action = np.array(tcp_action, dtype=np.float32)
    episode_ends = np.array(episode_ends, dtype=np.int64)

    # temporary dummy point cloud: required key, but not meaningful yet
    point_cloud = np.zeros((len(state), 1024, 6), dtype=np.float32)

    print("head_camera:", head_camera.shape)
    print("state:", state.shape)
    print("action:", action.shape)
    print("tcp_action:", tcp_action.shape)
    print("point_cloud:", point_cloud.shape)
    print("episode_ends:", episode_ends)

    if os.path.exists(OUT_ZARR):
        shutil.rmtree(OUT_ZARR)

    os.makedirs(os.path.dirname(OUT_ZARR), exist_ok=True)

    root = zarr.group(OUT_ZARR)
    data = root.create_group("data")
    meta = root.create_group("meta")

    compressor = zarr.Blosc(cname="zstd", clevel=3, shuffle=1)

    data.create_dataset("head_camera", data=head_camera, chunks=(100, *head_camera.shape[1:]), overwrite=True, compressor=compressor)
    data.create_dataset("state", data=state, chunks=(100, state.shape[1]), dtype="float32", overwrite=True, compressor=compressor)
    data.create_dataset("action", data=action, chunks=(100, action.shape[1]), dtype="float32", overwrite=True, compressor=compressor)
    data.create_dataset("tcp_action", data=tcp_action, chunks=(100, tcp_action.shape[1]), dtype="float32", overwrite=True, compressor=compressor)
    data.create_dataset("point_cloud", data=point_cloud, chunks=(100, point_cloud.shape[1], point_cloud.shape[2]), dtype="float32", overwrite=True, compressor=compressor)
    meta.create_dataset("episode_ends", data=episode_ends, dtype="int64", overwrite=True, compressor=compressor)

    print("saved:", OUT_ZARR)

if __name__ == "__main__":
    main()
