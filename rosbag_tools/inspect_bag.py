from rosbags.rosbag2 import Reader

bag_path = "/home/cartin/rosbag_ws/maniflow dataset/session_20260609_022859_filtered/"

with Reader(bag_path) as reader:
    print("Topics:")
    for connection in reader.connections:
        print(connection.topic, connection.msgtype)
