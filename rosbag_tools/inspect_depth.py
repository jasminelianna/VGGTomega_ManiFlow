from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore

bag_path = "/home/cartin/rosbag_ws/maniflow dataset/session_20260609_022859_filtered"

typestore = get_typestore(Stores.ROS2_HUMBLE)

with Reader(bag_path) as reader:
    for connection, timestamp, rawdata in reader.messages():
        if connection.topic == "/zed/zed_node/depth/depth_registered":
            msg = typestore.deserialize_cdr(rawdata, connection.msgtype)

            print("height =", msg.height)
            print("width =", msg.width)
            print("encoding =", msg.encoding)

            break
