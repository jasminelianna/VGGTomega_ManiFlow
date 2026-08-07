from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore

bag_path = "/home/cartin/rosbag_ws/maniflow dataset/session_20260609_022859_filtered"

typestore = get_typestore(Stores.ROS2_HUMBLE)

with Reader(bag_path) as reader:
    for connection, timestamp, rawdata in reader.messages():
        if connection.topic in [
            "/robot1/joint_states",
            "/robot2/joint_states",
            "/gripper1/joint_states",
            "/gripper2/joint_states"
        ]:
            msg = typestore.deserialize_cdr(rawdata, connection.msgtype)

            print(connection.topic)
            print("names:", msg.name)
            print("positions:", msg.position)
            print()
            break
