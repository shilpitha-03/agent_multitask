"""Connect to the follower without the arm sagging.

SO101Follower.connect() always runs configure(), which switches torque OFF for a moment. On an
arm that is holding a pose under torque (e.g. left there by tools/pose_arm.py) that lets it drop
briefly and then snap back to its goal. attach_follower() instead:
  - torque already ON on every motor: only opens the port (no writes). The motors were configured
    by whatever switched torque on, in this power cycle.
  - otherwise: runs the normal configure(), but sets Goal_Position = Present_Position before
    torque comes back on, so the arm stiffens where it is instead of jumping to an old goal.
Returns a pick_place.Arm (the classical pipeline's wrapper: q6/send/hold/move/release).
"""
from __future__ import annotations

from types import ModuleType


def attach_follower(PP: ModuleType, port: str, robot_id: str, leader_port: str | None = None,
                    leader_id: str | None = None):
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    robot = SO101Follower(SO101FollowerConfig(port=port, id=robot_id, use_degrees=True,
                                              disable_torque_on_disconnect=False))
    bus = robot.bus
    bus.connect()                                   # open + ping (reads only)
    try:
        torque = bus.sync_read("Torque_Enable", normalize=False)
        if all(int(v) == 1 for v in torque.values()):
            how = "attached to the holding arm (torque was on: not reconfigured, no sag)"
        else:
            orig = bus.configure_motors

            def configure_then_freeze():
                orig()
                bus.sync_write("Goal_Position", bus.sync_read("Present_Position"))

            bus.configure_motors = configure_then_freeze
            try:
                robot.configure()                   # torque back on at the present position
            finally:
                bus.configure_motors = orig
            how = "torque was off: configured, then torque on where the arm is"
    except Exception:
        # e.g. a servo stops answering half-way through configure() (power / cable). Close the port so a
        # retry in the same process starts clean. No torque write here: the bus is not answering anyway.
        try:
            bus.port_handler.closePort()
        except Exception:                           # noqa: BLE001
            pass
        raise

    arm = PP.Arm.__new__(PP.Arm)                    # same object pick_place.Arm.__init__ builds
    arm.robot = robot
    arm.last_cmd = None
    arm.last_meas, arm.last_meas_t = None, 0.0
    arm.leader = None
    if leader_port:
        from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig
        arm.leader = SO101Leader(SO101LeaderConfig(port=leader_port, id=leader_id, use_degrees=True))
        arm.leader.connect(calibrate=False)
    return arm, how
