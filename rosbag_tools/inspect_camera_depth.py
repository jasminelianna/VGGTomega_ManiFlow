import numpy as np

from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore


BAG_PATH = (
    "/home/cartin/rosbag_ws/maniflow dataset/"
    "session_20260609_022859_filtered"
)

CAMERA_INFO_TOPIC = "/zed/zed_node/depth/camera_info"
DEPTH_TOPIC = "/zed/zed_node/depth/depth_registered"

typestore = get_typestore(Stores.ROS2_HUMBLE)

found_camera_info = False
found_depth = False

with Reader(BAG_PATH) as reader:
    for connection, timestamp, rawdata in reader.messages():

        if (
            connection.topic == CAMERA_INFO_TOPIC
            and not found_camera_info
        ):
            msg = typestore.deserialize_cdr(
                rawdata,
                connection.msgtype,
            )

            camera_matrix = np.asarray(
                msg.k,
                dtype=np.float64,
            ).reshape(3, 3)

            print("CAMERA INFO")
            print("width:", msg.width)
            print("height:", msg.height)
            print("distortion model:", msg.distortion_model)
            print("K matrix:")
            print(camera_matrix)
            print("fx:", camera_matrix[0, 0])
            print("fy:", camera_matrix[1, 1])
            print("cx:", camera_matrix[0, 2])
            print("cy:", camera_matrix[1, 2])
            print()

            found_camera_info = True

        if connection.topic == DEPTH_TOPIC and not found_depth:
            msg = typestore.deserialize_cdr(
                rawdata,
                connection.msgtype,
            )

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

            depth = depth[:, :msg.width].astype(np.float32)

            valid = depth[
                np.isfinite(depth) & (depth > 0)
            ]

            print("DEPTH IMAGE")
            print("encoding:", msg.encoding)
            print("shape:", depth.shape)
            print("step bytes:", msg.step)
            print("valid pixels:", valid.size)

            if valid.size > 0:
                print("minimum:", float(valid.min()))
                print("median:", float(np.median(valid)))
                print("maximum:", float(valid.max()))
                print(
                    "percentiles 1, 50, 99:",
                    np.percentile(valid, [1, 50, 99]),
                )

            found_depth = True

        if found_camera_info and found_depth:
            break

if not found_camera_info:
    print("ERROR: CameraInfo message was not found.")

if not found_depth:
    print("ERROR: Depth message was not found.")
