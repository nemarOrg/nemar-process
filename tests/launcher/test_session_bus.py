"""The session bus the launcher gives the container runtime (nemarOrg/nemar-process#127).

Rootless Apptainer (and Podman) apply ``--memory`` and ``--cpus`` under cgroup v2 through the user's
systemd instance, over the session bus. ``run.runtime_environment`` adds
``DBUS_SESSION_BUS_ADDRESS=unix:path=<XDG_RUNTIME_DIR>/bus`` only when ``XDG_RUNTIME_DIR`` is the user's
private directory and ``bus`` in it is a socket the user owns, not a link; an inherited value is never
passed on. Real directories and a real Unix socket throughout.
"""

from __future__ import annotations

import os
import shutil
import socket
import tempfile

import pytest
from nemar_launch import run
from nemar_launch.codes import Env

BOGUS = b"unix:path=/elsewhere/bus"


@pytest.fixture
def runtime_dir():
    # a short path: a Unix socket path is limited to about 100 bytes, which a pytest tmp_path can exceed
    path = tempfile.mkdtemp(prefix="nmrxdg", dir="/tmp")
    os.chmod(path, 0o700)
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def bus(runtime_dir):
    held = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    path = os.path.join(runtime_dir, "bus")
    held.bind(path)
    yield path
    held.close()


def env_of(runtime_dir: str) -> Env:
    return Env(
        {
            b"PATH": b"/usr/bin:/bin",
            b"XDG_RUNTIME_DIR": os.fsencode(runtime_dir),
            b"DBUS_SESSION_BUS_ADDRESS": BOGUS,  # inherited, and never to be passed on
        }
    )


def test_the_users_socket_is_the_bus_the_runtime_gets(runtime_dir, bus):
    environment = run.runtime_environment(env_of(runtime_dir))
    assert environment[b"DBUS_SESSION_BUS_ADDRESS"] == b"unix:path=" + os.fsencode(bus)
    assert environment[b"XDG_RUNTIME_DIR"] == os.fsencode(runtime_dir)


def test_a_missing_bus_passes_no_value_and_ignores_the_inherited_one(runtime_dir):
    environment = run.runtime_environment(env_of(runtime_dir))
    assert b"DBUS_SESSION_BUS_ADDRESS" not in environment
    assert set(environment) == {b"PATH", b"XDG_RUNTIME_DIR"}  # behavior as before


def test_a_regular_file_is_not_a_bus(runtime_dir):
    with open(os.path.join(runtime_dir, "bus"), "w"):
        pass
    assert run.session_bus_address(env_of(runtime_dir)) is None


def test_a_link_to_a_real_socket_is_not_a_bus(runtime_dir):
    elsewhere = tempfile.mkdtemp(prefix="nmrbus", dir="/tmp")
    held = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        held.bind(os.path.join(elsewhere, "s"))
        os.symlink(os.path.join(elsewhere, "s"), os.path.join(runtime_dir, "bus"))
        assert run.session_bus_address(env_of(runtime_dir)) is None
        assert b"DBUS_SESSION_BUS_ADDRESS" not in run.runtime_environment(env_of(runtime_dir))
    finally:
        held.close()
        shutil.rmtree(elsewhere, ignore_errors=True)


def test_no_bus_when_the_runtime_dir_is_not_the_users_private_one(runtime_dir, bus):
    os.chmod(runtime_dir, 0o755)
    assert run.session_bus_address(env_of(runtime_dir)) is None
    assert run.session_bus_address(Env({b"DBUS_SESSION_BUS_ADDRESS": BOGUS})) is None


def test_a_bus_path_a_dbus_address_would_need_escaped_is_refused():
    path = tempfile.mkdtemp(prefix="nmr;x=", dir="/tmp")
    held = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        os.chmod(path, 0o700)
        held.bind(os.path.join(path, "bus"))
        assert run.session_bus_address(env_of(path)) is None
    finally:
        held.close()
        shutil.rmtree(path, ignore_errors=True)


def test_the_inherited_value_is_not_on_the_passthrough_list():
    assert "DBUS_SESSION_BUS_ADDRESS" not in run.HOST_PASSTHROUGH


@pytest.mark.parametrize(
    ("runtime", "gets"), [(None, True), (b"apptainer", True), (b"podman", True), (b"docker", False)]
)
def test_only_apptainer_and_podman_get_the_bus(runtime_dir, bus, runtime, gets):
    mapping = env_of(runtime_dir).mapping()
    if runtime is not None:
        mapping[b"NEMAR_CONTAINER_RUNTIME"] = runtime
    environment = run.runtime_environment(Env(mapping))
    assert (b"DBUS_SESSION_BUS_ADDRESS" in environment) is gets
    assert environment[b"XDG_RUNTIME_DIR"] == os.fsencode(runtime_dir)  # passed through as before
