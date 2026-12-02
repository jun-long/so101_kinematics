"""Print the follower's joint positions (lerobot degrees) continuously, torque OFF so you can pose
the arm by hand. Used to measure the zero offsets / signs in config/project.json.

!! The arm goes limp when torque is disabled: hold it before pressing Enter. !!

    python scripts/read_joints.py --port /dev/ttyACM0 --id my_awesome_follower_arm
Ctrl+C to stop.
"""

import argparse
import time

from lerobot.robots.so_follower import SO101Follower, SOFollowerRobotConfig

ap = argparse.ArgumentParser()
ap.add_argument("--port", default="/dev/ttyACM0")
ap.add_argument("--id", default="my_awesome_follower_arm")
args = ap.parse_args()

robot = SO101Follower(SOFollowerRobotConfig(port=args.port, id=args.id))
robot.connect(calibrate=False)
input("Hold the arm, then press Enter to disable torque...")
robot.bus.disable_torque()
try:
    while True:
        q = robot.bus.sync_read("Present_Position")
        print("  ".join(f"{k}={v:7.1f}" for k, v in q.items()), end="\r", flush=True)
        time.sleep(0.1)
except KeyboardInterrupt:
    print()
finally:
    robot.bus.disconnect(disable_torque=True)
