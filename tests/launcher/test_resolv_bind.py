"""The one host file an Apptainer container gets: ``/etc/resolv.conf``, checked and bound read-only.

The isolation flags (``--containall --cleanenv --no-home --no-mount bind-paths``) leave the container's
``/etc/resolv.conf`` empty on Ubuntu hosts with ``systemd-resolved`` (measured 2026-11 on Apptainer
1.5.5), so a recipe that reads its Zarr stores over HTTPS cannot resolve a host name. ``run.build_argv``
therefore adds ``--bind /etc/resolv.conf:/etc/resolv.conf:ro`` after the job's directory binds, for every
job, once the file the link resolves to is a regular file with no group or other write bit, owned by root
or by the ``systemd-resolve`` account. Docker and Podman are unchanged (the engine writes its own).

The check is ``run.check_resolv_source(path, owners)``: tests that cannot run as root refuse and accept
files they make themselves by passing the owners; one test pins the production defaults.
"""

from __future__ import annotations

import os
import pwd
import stat
from pathlib import Path

import pytest
from harness import make_bundle
from nemar_launch import run, runtime, settings
from nemar_launch.codes import Failure
from test_runtime_docker import REFERENCE, RUNNER, parsed_spec
from test_runtime_podman import make

RESOLV = "/etc/resolv.conf:/etc/resolv.conf:ro"
ME = os.getuid()


def directory_binds() -> list[run.Bind]:
    return [
        run.Bind("/scratch/work", "/work", False),
        run.Bind("/scratch/tmp", "/tmp", False),
        run.Bind("/scratch/code", "/code", True),
        run.Bind("/scratch/data", "/data/nm000104", True),
        run.Bind("/scratch/serving-index", "/data/serving-index", True),
        run.Bind("/scratch/derived", "/data/derived", True),
    ]


def refused(path: Path, owners: tuple[int, ...]) -> Failure:
    with pytest.raises(Failure) as caught:
        run.check_resolv_source(str(path), owners)
    return caught.value


def regular(path: Path, mode: int = 0o644) -> Path:
    path.write_text("nameserver 127.0.0.1\n", encoding="utf-8")
    path.chmod(mode)
    return path


def my_account() -> str:
    """The test user's account name, which stands in for ``systemd-resolve`` (a uid with no account
    entry, as in some containers, cannot)."""
    try:
        return pwd.getpwuid(ME).pw_name
    except KeyError:
        pytest.skip("the test user's uid has no account entry to look up by name")


def root_owned_host_file() -> str:
    """A regular file on this host owned by root and writable by root alone (the account files)."""
    for candidate in ("/etc/passwd", "/etc/group", "/etc/hosts"):
        real = os.path.realpath(candidate)
        try:
            info = os.lstat(real)
        except OSError:
            continue
        if stat.S_ISREG(info.st_mode) and info.st_uid == 0 and not info.st_mode & 0o022:
            return real
    pytest.skip("no regular file here is owned by root and writable by root alone")


# ---- the command line --------------------------------------------------------------------------------


# the runtime path as the launcher passes it (a bare `apptainer` id would mark the test a container test)
@pytest.mark.parametrize("name", ["/usr/bin/apptainer", "/usr/bin/singularity"])
def test_the_resolver_is_bound_read_only_once_right_after_the_directory_binds(name):
    job = parsed_spec(resources={"gpus": 1}, env={"OMP_NUM_THREADS": "2"})
    binds = directory_binds()
    argv = run.build_argv(name, job, "/s/i.sif", binds, "0")
    assert argv.count(RESOLV) == 1
    assert [a for a in argv if "resolv.conf" in a] == [RESOLV]
    last_directory = argv.index(binds[-1].argument())
    assert argv[last_directory + 1 : last_directory + 3] == ["--bind", RESOLV]
    assert argv[last_directory + 3] == "--nv"  # and before the GPU flag and every --env
    sources = [argv[i + 1].split(":")[0] for i, a in enumerate(argv) if a == "--bind"]
    assert sources == [b.source for b in binds] + ["/etc/resolv.conf"]  # the only host file


def test_the_resolver_is_bound_even_with_no_directory_bind():
    argv = run.build_argv("apptainer", parsed_spec(), "/s/i.sif", [])
    at = argv.index(RESOLV)
    assert argv[at - 3 : at] == ["--pwd", "/work", "--bind"]  # right after the working directory
    assert argv[at + 1 : at + 3] == ["--env", "NEMAR_OUT=/work/outputs"]  # before the environment


def test_build_argv_checks_the_resolver_before_it_binds_it(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "RESOLV_CONF", str(tmp_path))  # a directory, not a file
    with pytest.raises(Failure) as caught:
        run.build_argv("apptainer", parsed_spec(), "/s/i.sif", directory_binds())
    assert (caught.value.code, caught.value.detail) == ("runtime_error", "bind_source_unsafe")


@pytest.mark.skipif(ME == 0, reason="as root every file the test makes is owned by root")
def test_build_argv_takes_the_owner_from_the_resolver_account_by_name(tmp_path, monkeypatch):
    target = regular(tmp_path / "stub-resolv.conf")  # the test user stands in for systemd-resolve
    link = tmp_path / "resolv.conf"
    link.symlink_to(target)
    monkeypatch.setattr(run, "RESOLV_CONF", str(link))
    monkeypatch.setattr(run, "RESOLV_ACCOUNT", my_account())
    argv = run.build_argv("apptainer", parsed_spec(), "/s/i.sif", [])
    bind = "{0}:{0}:ro".format(link)  # the link, as the runtime resolves it
    assert argv[argv.index(bind) - 1] == "--bind"
    monkeypatch.setattr(run, "RESOLV_ACCOUNT", "nemar-no-such-account")
    with pytest.raises(Failure) as caught:
        run.build_argv("apptainer", parsed_spec(), "/s/i.sif", [])
    assert caught.value.detail == "bind_source_unsafe"


def test_a_launch_whose_resolver_is_unsafe_fails_closed_before_the_container_starts(
    rig, tmp_path_factory, monkeypatch
):
    elsewhere = tmp_path_factory.mktemp("resolver")
    monkeypatch.setattr(run, "RESOLV_CONF", str(elsewhere / "missing"))
    bundle = rig.set_bundle(make_bundle({"run.py": "pass\n"}))
    launch = rig.launch(rig.spec(runtime="python", entry="run.py", bundle=bundle))
    assert launch.exit == 13
    assert (launch.result["failure_code"], launch.result["detail"]) == (
        "runtime_error",
        "bind_source_unsafe",
    )
    assert rig.runtime_calls() == []
    assert str(elsewhere) not in launch.log


def test_docker_and_podman_are_not_given_the_resolver(rig):
    binds = [run.Bind("/w", "/work", False), run.Bind("/c", "/code", True)]
    limits = settings.Limits(2, 512)
    engines = [
        runtime.Engine("docker", "/bin/docker"),
        runtime.Engine("podman", "/bin/podman", make(rig.tmp)),
    ]
    for engine in engines:
        argv = runtime.build_argv(engine, parsed_spec(), REFERENCE, "n", binds, limits, RUNNER)
        assert not [a for a in argv if "resolv.conf" in a], engine.name
        mounts = [argv[i + 1] for i, a in enumerate(argv) if a == "--mount"]
        assert mounts == ["type=bind,src=/w,dst=/work", "type=bind,src=/c,dst=/code,readonly"]


# ---- the check ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", [0o664, 0o646, 0o666])
def test_a_link_to_a_file_writable_by_its_group_or_others_is_refused(tmp_path, mode):
    target = regular(tmp_path / "stub-resolv.conf", mode)
    link = tmp_path / "resolv.conf"
    link.symlink_to(target)
    failure = refused(link, (ME,))  # the owner is accepted: only the write bit refuses it
    assert (failure.code, failure.detail) == ("runtime_error", "bind_source_unsafe")


def test_a_file_owned_by_an_account_that_is_not_accepted_is_refused(tmp_path):
    failure = refused(regular(tmp_path / "resolv.conf"), (ME + 1,))
    assert failure.detail == "bind_source_unsafe"


def test_a_directory_is_refused(tmp_path):
    target = tmp_path / "stub"
    target.mkdir(mode=0o755)
    link = tmp_path / "resolv.conf"
    link.symlink_to(target)
    assert refused(target, (ME,)).detail == "bind_source_unsafe"
    assert refused(link, (ME,)).detail == "bind_source_unsafe"


def test_a_missing_file_or_a_dangling_link_is_refused(tmp_path):
    link = tmp_path / "resolv.conf"
    link.symlink_to(tmp_path / "gone")
    assert refused(tmp_path / "missing", (ME,)).detail == "bind_source_unsafe"
    assert refused(link, (ME,)).detail == "bind_source_unsafe"


def test_a_link_loop_is_refused(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.symlink_to(b)
    b.symlink_to(a)
    assert refused(a, (ME,)).detail == "bind_source_unsafe"


def test_a_refusal_names_no_path_but_etc_resolv_conf(tmp_path):
    target = regular(tmp_path / "stub-resolv.conf", 0o666)
    directory = tmp_path / "dir"
    directory.mkdir()
    cases = [
        (tmp_path / "missing", (ME,)),
        (directory, (ME,)),
        (target, (ME + 1,)),
        (target, (ME,)),
    ]
    for path, owners in cases:
        failure = refused(path, owners)
        assert "/etc/resolv.conf" in failure.message
        assert str(tmp_path) not in failure.message
        assert str(tmp_path) not in str(failure)


def test_a_root_owned_file_through_a_link_is_accepted(tmp_path):
    link = tmp_path / "resolv.conf"
    link.symlink_to(root_owned_host_file())
    run.check_resolv_source(str(link), (0,))


def test_a_file_owned_by_the_resolver_account_is_accepted(tmp_path):
    target = regular(tmp_path / "stub-resolv.conf")
    link = tmp_path / "resolv.conf"
    link.symlink_to(target)
    run.check_resolv_source(str(link), (0, ME))  # ME stands in for the systemd-resolve uid
    run.check_resolv_source(str(target), (0, ME))


# ---- the owners and the production defaults ----------------------------------------------------------


def test_the_owners_are_root_and_the_named_account_or_root_alone_without_it():
    assert run.resolv_owners(my_account()) == (0, ME)
    assert run.resolv_owners("nemar-no-such-account") == (0,)


def test_the_production_defaults_are_etc_resolv_conf_and_root_or_systemd_resolve():
    assert run.RESOLV_CONF == "/etc/resolv.conf"
    assert run.RESOLV_ACCOUNT == "systemd-resolve"
    try:
        expected = (0, pwd.getpwnam("systemd-resolve").pw_uid)
    except KeyError:
        expected = (0,)
    assert run.resolv_owners(run.RESOLV_ACCOUNT) == expected
    assert run.resolv_bind() == run.Bind("/etc/resolv.conf", "/etc/resolv.conf", True)
