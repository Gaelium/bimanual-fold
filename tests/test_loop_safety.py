"""The real loop's safety checks (spec 9 E4 readiness gate; decision 046): mock arms only, never a serial port, the
bridge's safety defaults kept, loopback only, never ports 5173/5174/5183."""

from __future__ import annotations

import os
import stat

import pytest

from real.loop import safety


def test_a_device_path_or_com_port_is_a_real_serial_port():
    for p in ("/dev/tty.usbserial-1410", "/dev/cu.usbmodem14101", "/dev/ttyUSB0", "/dev/ttyACM0", "COM3", "com12"):
        assert safety.looks_like_serial_port(p), p
    for p in ("mock", "", "MOCK"):
        assert not safety.looks_like_serial_port(p), p


def test_an_existing_character_device_is_a_real_serial_port(tmp_path, monkeypatch):
    real_stat = os.stat

    def fake_stat(path, *a, **k):
        if str(path) == "/tmp/some-adapter":
            class S:
                st_mode = stat.S_IFCHR | 0o600
            return S()
        return real_stat(path, *a, **k)

    monkeypatch.setattr(safety.os, "stat", fake_stat)
    assert safety.looks_like_serial_port("/tmp/some-adapter")


def test_the_loop_refuses_any_configured_port_that_is_not_the_mock():
    safety.check_arm_ports({"left": "mock", "right": "mock"})
    with pytest.raises(safety.SafetyError, match="serial"):
        safety.check_arm_ports({"left": "mock", "right": "/dev/tty.usbserial-1"})
    with pytest.raises(safety.SafetyError, match="mock"):
        safety.check_arm_ports({"left": "mock", "right": "something-else"})


def test_bridge_commands_must_be_the_mock_and_keep_the_safety_defaults(tmp_path):
    base = ["py", "-u", "-m", "bridge", "--mock", "--ws-port", "5401", "--watchdog-ms", "450",
            "--mock-fault-file", "f", "--mock-event-log", "e"]
    safety.check_bridge_command(base)
    with pytest.raises(safety.SafetyError, match="--mock"):
        safety.check_bridge_command([c for c in base if c != "--mock"])
    with pytest.raises(safety.SafetyError, match="dead-man"):
        safety.check_bridge_command(base[:8] + ["900"] + base[9:])
    for flag in ("--torque-limit", "--max-temp", "--max-load", "--speed", "--accel", "--kp", "--kd", "--ki", "--gain",
                 "--port", "--serial-port", "--allow-origin", "--allow-dev-origins", "--ws-host"):
        with pytest.raises(safety.SafetyError):
            safety.check_bridge_command(base + [flag, "1"])
    with pytest.raises(safety.SafetyError, match="port"):
        safety.check_bridge_command(base[:6] + ["5174"] + base[7:])


def test_ports_are_loopback_and_never_the_dev_servers():
    for p in (5173, 5174, 5183, 80, 5299):
        with pytest.raises(safety.SafetyError):
            safety.check_port(p)
    assert safety.check_port(5310) == 5310
    p = safety.free_port()
    assert p >= 5300 and p not in (5173, 5174, 5183)


def test_profiles_must_point_at_a_loopback_bridge():
    safety.check_bridge_url("ws://127.0.0.1:5401")
    for bad in ("ws://192.168.1.4:5401", "wss://example.org:5401", "ws://127.0.0.1:5174", "ws://127.0.0.1"):
        with pytest.raises(safety.SafetyError):
            safety.check_bridge_url(bad)
