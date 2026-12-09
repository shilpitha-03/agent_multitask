"""skills/arm.py: attach_follower with a fake robot (no serial port, no arm)."""
from types import SimpleNamespace

import pytest

import lerobot.robots.so_follower as so_follower
from skills.arm import attach_follower


class FakeBus:
    def __init__(self, torque, fail_in_configure):
        self.torque, self.fail = torque, fail_in_configure
        self.port_handler = SimpleNamespace(closed=False)
        self.port_handler.closePort = lambda: setattr(self.port_handler, "closed", True)
        self.motors = ["shoulder_pan"]

    def connect(self):
        pass

    def sync_read(self, name, normalize=True):
        return {"shoulder_pan": self.torque} if name == "Torque_Enable" else {"shoulder_pan": 0.0}

    def sync_write(self, name, values):
        pass

    def configure_motors(self):
        pass


def _fake_robot(bus):
    class Robot:
        def __init__(self, cfg):
            self.bus = bus

        def configure(self):
            self.bus.configure_motors()
            if self.bus.fail:
                raise ConnectionError("Failed to write 'I_Coefficient' on id_=1 with '0' after 1 tries. "
                                      "[TxRxResult] There is no status packet!")
    return Robot


def test_a_failed_configure_closes_the_port(monkeypatch):
    bus = FakeBus(torque=0, fail_in_configure=True)
    monkeypatch.setattr(so_follower, "SO101Follower", _fake_robot(bus))
    monkeypatch.setattr(so_follower, "SO101FollowerConfig", lambda **kw: kw)
    with pytest.raises(ConnectionError, match="no status packet"):
        attach_follower(SimpleNamespace(Arm=object), "/dev/fake", "so101_follower_vasco")
    assert bus.port_handler.closed


def test_attach_to_a_holding_arm_keeps_the_port_open(monkeypatch):
    bus = FakeBus(torque=1, fail_in_configure=True)       # torque on: configure() is never called
    monkeypatch.setattr(so_follower, "SO101Follower", _fake_robot(bus))
    monkeypatch.setattr(so_follower, "SO101FollowerConfig", lambda **kw: kw)

    class Arm:
        pass
    arm, how = attach_follower(SimpleNamespace(Arm=Arm), "/dev/fake", "so101_follower_vasco")
    assert "not reconfigured" in how and not bus.port_handler.closed and arm.robot.bus is bus
