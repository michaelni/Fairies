"""
/*
 * Copyright (C) 2026 Michael Niedermayer
 *
 * This file is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License version 2 as
 * published by the Free Software Foundation.
 *
 * This file is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License version 2 for more details.
 *
 * Additional permission:
 *
 * Michael Niedermayer is permitted to relicense this file, in whole or
 * in part, under any version of the GNU General Public License, the GNU
 * Affero General Public License, or the GNU Lesser General Public License
 * published by the Free Software Foundation.
 *
 * This additional permission is personal to Michael Niedermayer.  It is
 * not transferable and does not grant any other person permission to
 * relicense this file under a different license.
 *
 * This additional permission may be removed from modified copies of this
 * file.  Removal of this additional permission does not affect the
 * licensing of the file under the GNU General Public License version 2.
 */

Unit tests for the vendor-agnostic ``podman_host`` module.

Podman is always reached as ``ssh host podman ...``; these tests mock
subprocess so no real podman/ssh is needed, locking down argv
composition (the ssh wrapping, tar-streamed build context, podman cp
tar stream) and the persistent ``ContainerShellSession`` protocol. The
session tests run the *real* in-container agent
(``containers/fairy_agent.py``) directly over a pipe -- no container -- so
they double as the regression test for the live transport.
"""

from __future__ import annotations

import io
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import podman_host as lc  # noqa: E402
from test_service_log import use_own_log  # noqa: E402

AGENT = REPO_ROOT / "containers" / "fairy_agent.py"
HOST = lc.RemoteHost("fairy@h")
SSH_PREFIX = [
    "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
    "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=3",
    "-o", "LogLevel=ERROR", "fairy@h",
]


def setUpModule() -> None:
    unittest.enterModuleContext(
        mock.patch.object(lc, "_CONNECTIONS_POOLABLE", False))


def _ssh(remote_cmd: str) -> list[str]:
    """Expected argv for a fixed-shape podman command run over HOST."""
    return [*SSH_PREFIX, remote_cmd]


def _completed(returncode: int, stdout: bytes = b"", stderr: bytes = b"") -> mock.Mock:
    cp = mock.Mock()
    cp.returncode = returncode
    cp.stdout = stdout
    cp.stderr = stderr
    return cp


class _FakePopen:
    """subprocess.Popen stand-in for the tar|build and tar|cp pipelines."""

    def __init__(self, argv, rc: int = 0, *, comm=(b"", b""), **_kwargs) -> None:
        self.argv = argv
        self._rc = rc
        self.returncode = rc
        self.stdout = mock.Mock()
        self._comm = comm

    def wait(self, timeout=None):  # noqa: ARG002
        return self._rc

    def communicate(self, timeout=None):  # noqa: ARG002
        self.returncode = self._rc
        return self._comm

    def kill(self) -> None:
        pass


class RemoteHostTests(unittest.TestCase):
    def test_argv_shlex_joins_remote_command(self) -> None:
        argv = HOST.argv(["podman", "cp", "/m/a b/.git", "cid:/work/a/.git"])
        self.assertEqual(_ssh("podman cp '/m/a b/.git' cid:/work/a/.git"), argv)

    def test_argv_adds_identity_when_set(self) -> None:
        host = lc.RemoteHost("fairy@h", identity="/k/id")
        self.assertEqual(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
             "-o", "ServerAliveInterval=30",
             "-o", "ServerAliveCountMax=3", "-o", "LogLevel=ERROR",
             "-i", "/k/id", "fairy@h", "true"],
            host.argv(["true"]),
        )

    def test_argv_adds_port_when_set(self) -> None:
        host = lc.RemoteHost("fairy@h", port=17022)
        self.assertEqual(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
             "-o", "ServerAliveInterval=30",
             "-o", "ServerAliveCountMax=3", "-o", "LogLevel=ERROR",
             "-p", "17022", "fairy@h", "true"],
            host.argv(["true"]),
        )

    def test_run_on_remote_host_captures_result(self) -> None:
        with mock.patch.object(lc.subprocess, "run") as run:
            run.return_value = _completed(0, stdout=b"ok")
            res = lc.run_on_remote_host(HOST, "podman", "cp", "/m/.git", "cid:/work/.git")
        self.assertEqual(0, res.returncode)
        self.assertEqual(b"ok", res.stdout)
        self.assertEqual(_ssh("podman cp /m/.git cid:/work/.git"), run.call_args.args[0])

    def test_run_on_remote_host_raises_host_unresponsive_when_ssh_cannot_connect(self) -> None:
        no_route = _completed(
            255, stderr=b"ssh: connect to host h port 22: No route to host")
        with mock.patch.object(lc.subprocess, "run", return_value=no_route) as run:
            with self.assertRaisesRegex(
                    lc.HostUnresponsive,
                    "^ssh cannot reach fairy@h: ssh: connect to host h port 22: "
                    "No route to host$"):
                lc.run_on_remote_host(HOST, "podman", "image", "exists", "img")
        self.assertEqual(_ssh("true"), run.call_args.args[0])

    def test_run_on_remote_host_returns_a_255_exit_of_a_reachable_host(self) -> None:
        with mock.patch.object(lc.subprocess, "run", side_effect=[
                _completed(255), _completed(0)]):
            res = lc.run_on_remote_host(HOST, "podman", "exec", "cid", "git", "push")
        self.assertEqual(255, res.returncode)

    def test_run_on_remote_host_raises_host_unresponsive_when_the_probe_times_out(self) -> None:
        with mock.patch.object(lc.subprocess, "run", side_effect=[
                _completed(255), subprocess.TimeoutExpired("ssh", 30.0)]), \
                self.assertLogs(lc.logger, level="ERROR"):
            with self.assertRaisesRegex(lc.HostUnresponsive, "^ssh cannot reach fairy@h: "):
                lc.run_on_remote_host(HOST, "podman", "image", "exists", "img")

    def test_twenty_commands_for_a_host_that_is_down_make_one_attempt(self) -> None:
        use_own_log(self)
        no_route = _completed(
            255, stderr=b"ssh: connect to host h port 22: No route to host")
        with mock.patch.object(lc.subprocess, "run", return_value=no_route) as run, \
                self.assertLogs(lc.service_log.logger, "WARNING"):
            for _ in range(20):
                with self.assertRaises(lc.HostUnresponsive):
                    lc.run_on_remote_host(HOST, "podman", "image", "exists", "img")
        self.assertEqual([_ssh("podman image exists img"), _ssh("true")],
                         [call.args[0] for call in run.call_args_list])

    def test_a_command_that_timed_out_on_a_host_that_answers_holds_nothing(self) -> None:
        use_own_log(self)
        with mock.patch.object(lc.subprocess, "run", side_effect=[
                subprocess.TimeoutExpired("ssh", 1.0), _completed(0),
                _completed(0, stdout=b"ok")]):
            with self.assertRaises(lc.HostUnresponsive):
                lc.run_on_remote_host(HOST, "sleep", "9")
            self.assertEqual(b"ok", lc.run_on_remote_host(HOST, "true").stdout)

    def test_a_command_that_timed_out_on_a_host_that_is_down_holds_it(self) -> None:
        use_own_log(self)
        with mock.patch.object(lc.subprocess, "run", side_effect=[
                subprocess.TimeoutExpired("ssh", 1.0),
                subprocess.TimeoutExpired("ssh", 30.0)]) as run, \
                self.assertLogs(level="WARNING"):
            for _ in range(2):
                with self.assertRaises(lc.HostUnresponsive):
                    lc.run_on_remote_host(HOST, "sleep", "9")
        self.assertEqual(2, run.call_count)

    def test_a_host_that_is_down_holds_no_other_host(self) -> None:
        use_own_log(self)
        other = lc.RemoteHost("fairy@other")
        with mock.patch.object(lc.subprocess, "run", side_effect=[
                _completed(255), _completed(255), _completed(0, stdout=b"ok")]), \
                self.assertLogs(lc.service_log.logger, "WARNING"):
            with self.assertRaises(lc.HostUnresponsive):
                lc.run_on_remote_host(HOST, "true")
            self.assertEqual(b"ok", lc.run_on_remote_host(other, "true").stdout)

    def test_run_on_remote_host_reuses_the_connection_of_an_ended_command(self) -> None:
        with tempfile.TemporaryDirectory() as control_dir, \
                mock.patch.object(lc, "_CONNECTIONS_POOLABLE", True), \
                mock.patch.object(lc, "_SSH_CONTROL_DIR", Path(control_dir)), \
                mock.patch.object(lc, "_idle_control_paths", {}), \
                mock.patch.object(lc.subprocess, "run",
                                  return_value=_completed(1)) as run:
            lc.run_on_remote_host(HOST, "true")
            lc.run_on_remote_host(HOST, "true")
        first, second = (call.args[0] for call in run.call_args_list)
        self.assertIn(f"ControlPath={control_dir}", "".join(first))
        self.assertEqual(first, second)

    def test_run_on_remote_host_closes_the_connection_of_a_killed_command(self) -> None:
        with tempfile.TemporaryDirectory() as control_dir, \
                mock.patch.object(lc, "_CONNECTIONS_POOLABLE", True), \
                mock.patch.object(lc, "_SSH_CONTROL_DIR", Path(control_dir)), \
                mock.patch.object(lc, "_idle_control_paths", {}), \
                mock.patch.object(lc, "_ssh_reaches", return_value=False), \
                mock.patch.object(lc.subprocess, "run", side_effect=[
                    subprocess.TimeoutExpired("ssh", 1.0), _completed(0),
                    _completed(0)]) as run:
            with self.assertRaises(lc.HostUnresponsive):
                lc.run_on_remote_host(HOST, "sleep", "9")
            lc.run_on_remote_host(HOST, "true")
        killed, close, later = (call.args[0] for call in run.call_args_list)
        self.assertEqual([*killed[:-2], "-O", "exit", "fairy@h"], close)
        self.assertNotEqual(killed[:-2], later[:-2])

    def test_pooled_connections_in_use_together_differ(self) -> None:
        with tempfile.TemporaryDirectory() as control_dir, \
                mock.patch.object(lc, "_CONNECTIONS_POOLABLE", True), \
                mock.patch.object(lc, "_SSH_CONTROL_DIR", Path(control_dir)), \
                mock.patch.object(lc, "_idle_control_paths", {}), \
                lc.pooled_connection(HOST) as one, lc.pooled_connection(HOST) as other:
            self.assertNotEqual(one.ssh_opts, other.ssh_opts)

    def test_capped_run_captures_both_streams(self) -> None:
        with mock.patch.object(lc.subprocess, "Popen",
                               return_value=_StreamPopen(b"payload", rc=3,
                                                         stderr=b"warn")):
            res = lc.run_on_remote_host(HOST, "git", "bundle", "create", "-",
                                        max_output_bytes=1 << 20)
        self.assertEqual((3, b"payload", b"warn"),
                         (res.returncode, res.stdout, res.stderr))

    def test_capped_run_fails_closed_on_overrun(self) -> None:
        for flooded in ({"stdout": b"x" * 4096}, {"stderr": b"x" * 4096}):
            with self.subTest(flooded=flooded), \
                    mock.patch.object(lc.subprocess, "Popen",
                                      return_value=_StreamPopen(
                                          flooded.get("stdout", b""),
                                          stderr=flooded.get("stderr", b""))):
                with self.assertRaisesRegex(lc.ContainerInfraError, "cap"):
                    lc.run_on_remote_host(HOST, "git", "bundle", "create", "-",
                                          max_output_bytes=1024)

    def test_a_stalled_drain_fails_instead_of_truncating(self) -> None:
        class _StallingStream:
            def read(self, n):
                lc.time.sleep(5)
                return b""

            def close(self):
                pass

        popen = _StreamPopen(b"")
        popen.stdout = _StallingStream()
        with mock.patch.object(lc, "HOST_RESPONSE_MARGIN_S", 0.05), \
                mock.patch.object(lc.subprocess, "Popen", return_value=popen):
            with self.assertRaisesRegex(lc.ContainerInfraError, "stalled"):
                lc.run_on_remote_host(HOST, "git", "bundle", "create", "-",
                                      max_output_bytes=1024)

    def test_a_timed_out_capped_run_names_the_unresponsive_host(self) -> None:
        class _HangingPopen(_StreamPopen):
            def wait(self, timeout=None):
                if self.returncode is None and timeout is not None:
                    raise subprocess.TimeoutExpired("ssh", timeout)
                return super().wait(timeout)

        with mock.patch.object(lc.subprocess, "Popen",
                               return_value=_HangingPopen(b"")), \
                mock.patch.object(lc, "_ssh_reaches", return_value=False):
            with self.assertRaisesRegex(lc.HostUnresponsive, "^fairy@h did not answer "
                                        "within 1s: git bundle create -$"):
                lc.run_on_remote_host(HOST, "git", "bundle", "create", "-",
                                      timeout_s=1.0, max_output_bytes=1024)

    def test_a_timed_out_run_names_the_unresponsive_host(self) -> None:
        with mock.patch.object(lc.subprocess, "run",
                               side_effect=subprocess.TimeoutExpired("ssh", 60)):
            with self.assertRaisesRegex(lc.HostUnresponsive, "^fairy@h did not answer "
                                        "within 60s: podman ps$"):
                lc.run_on_remote_host(HOST, "podman", "ps", timeout_s=60.0)


class ImageTagExistsTests(unittest.TestCase):
    def test_true_when_podman_returns_zero(self) -> None:
        with mock.patch.object(lc.subprocess, "run") as run:
            run.return_value = _completed(0)
            self.assertTrue(lc.image_tag_exists("localhost/x:y", host=HOST))
        self.assertEqual(_ssh("podman image exists localhost/x:y"), run.call_args.args[0])

    def test_false_when_missing(self) -> None:
        with mock.patch.object(lc.subprocess, "run") as run:
            run.return_value = _completed(1)
            self.assertFalse(lc.image_tag_exists("nope:tag", host=HOST))

    def test_podman_failure_is_not_a_missing_image(self) -> None:
        stderr = (b'time="2026-09-29T20:10:24+02:00" level=error msg="invalid '
                  b'internal status, try resetting the pause process with '
                  b'\\"podman system migrate\\": could not find any running '
                  b'process: no such process"\n')
        with mock.patch.object(lc.subprocess, "run") as run:
            run.return_value = _completed(1, stderr=stderr)
            with self.assertRaisesRegex(lc.ContainerInfraError,
                                        "podman system migrate"):
                lc.image_tag_exists("localhost/x:y", host=HOST)


class EnsureIsolatedNetworkTests(unittest.TestCase):
    def test_skips_create_when_network_exists(self) -> None:
        with mock.patch.object(lc.subprocess, "run") as run:
            run.return_value = _completed(0)
            lc.ensure_isolated_network("fairy-isolated", host=HOST)
        self.assertEqual(1, run.call_count)
        self.assertEqual(_ssh("podman network exists fairy-isolated"),
                         run.call_args_list[0].args[0])

    def test_creates_network_when_missing(self) -> None:
        with mock.patch.object(lc.subprocess, "run") as run:
            run.side_effect = [_completed(1), _completed(0)]
            lc.ensure_isolated_network("fairy-isolated", host=HOST)
        self.assertEqual(2, run.call_count)
        self.assertEqual(_ssh("podman network create fairy-isolated"),
                         run.call_args_list[1].args[0])

    def test_raises_on_create_failure(self) -> None:
        with mock.patch.object(lc.subprocess, "run") as run:
            run.side_effect = [_completed(1), _completed(125, stderr=b"boom")]
            with self.assertRaisesRegex(RuntimeError, "boom"):
                lc.ensure_isolated_network("fairy-isolated", host=HOST)


class BuildImageIfNeededTests(unittest.TestCase):
    def _build(self, *, run_rc, popen_rcs, **kwargs):
        """Run build_image_if_needed with subprocess.run (image-exists
        precheck) and subprocess.Popen (tar | build) mocked. Returns the
        run mock and the list of Popen argvs."""
        popen_argvs: list = []

        def fake_popen(argv, **_kw):
            popen_argvs.append(argv)
            return _FakePopen(argv, rc=popen_rcs[len(popen_argvs) - 1])

        with mock.patch.object(lc.subprocess, "run", return_value=_completed(run_rc)) as run, \
                mock.patch.object(lc.subprocess, "Popen", side_effect=fake_popen):
            lc.build_image_if_needed(host=HOST, **kwargs)
        return run, popen_argvs

    def test_skips_build_when_image_exists(self) -> None:
        with mock.patch.object(lc.subprocess, "run", return_value=_completed(0)) as run, \
                mock.patch.object(lc.subprocess, "Popen") as popen:
            lc.build_image_if_needed(
                image_tag="fairy:latest",
                dockerfile=Path("/c/Containerfile"), context_dir=Path("/c"), host=HOST,
            )
        self.assertEqual(_ssh("podman image exists fairy:latest"), run.call_args.args[0])
        popen.assert_not_called()

    def test_builds_streaming_tar_context_over_ssh(self) -> None:
        run, popen_argvs = self._build(
            run_rc=1, popen_rcs=[0, 0],
            image_tag="fairy:latest",
            dockerfile=Path("/tmp/ctx/Containerfile"), context_dir=Path("/tmp/ctx"),
        )
        self.assertEqual(_ssh("podman image exists fairy:latest"), run.call_args.args[0])
        self.assertEqual(["tar", "-C", "/tmp/ctx", "-cf", "-", "."], popen_argvs[0])
        self.assertEqual(_ssh("podman build -t fairy:latest -f Containerfile -"),
                         popen_argvs[1])

    def test_build_inherits_stdio_no_capture(self) -> None:
        # Regression: build output (apt-get progress) must stream live, not
        # be captured and dumped only on failure.
        popen_kwargs: list = []

        def fake_popen(argv, **kw):
            popen_kwargs.append(kw)
            return _FakePopen(argv, rc=0)

        with mock.patch.object(lc.subprocess, "run", return_value=_completed(1)), \
                mock.patch.object(lc.subprocess, "Popen", side_effect=fake_popen):
            lc.build_image_if_needed(
                image_tag="fairy:latest",
                dockerfile=Path("/c/Containerfile"), context_dir=Path("/c"), host=HOST,
            )
        build_kwargs = popen_kwargs[1]
        self.assertNotIn("stdout", build_kwargs)
        self.assertNotIn("stderr", build_kwargs)
        self.assertNotIn("capture_output", build_kwargs)

    def test_force_rebuilds_without_precheck(self) -> None:
        run, popen_argvs = self._build(
            run_rc=0, popen_rcs=[0, 0],
            image_tag="fairy:latest",
            dockerfile=Path("/c/Containerfile"), context_dir=Path("/c"), force=True,
        )
        run.assert_not_called()
        self.assertEqual(2, len(popen_argvs))

    def test_build_failure_surfaces_rc(self) -> None:
        with mock.patch.object(lc.subprocess, "run", return_value=_completed(1)), \
                mock.patch.object(lc.subprocess, "Popen",
                                  side_effect=lambda argv, **kw: _FakePopen(argv, rc=2)):
            with self.assertRaisesRegex(RuntimeError, r"rc=2"):
                lc.build_image_if_needed(
                    image_tag="fairy:latest",
                    dockerfile=Path("/c/Containerfile"), context_dir=Path("/c"), host=HOST,
                )

    def test_build_injects_labels(self) -> None:
        _, popen_argvs = self._build(
            run_rc=1, popen_rcs=[0, 0],
            image_tag="fairy:latest",
            dockerfile=Path("/tmp/ctx/Containerfile"), context_dir=Path("/tmp/ctx"),
            labels={"fairy.containerfile-sha256": "deadbeef"},
        )
        self.assertEqual(
            _ssh("podman build -t fairy:latest "
                 "--label fairy.containerfile-sha256=deadbeef -f Containerfile -"),
            popen_argvs[1],
        )

    def test_dockerfile_outside_context_raises(self) -> None:
        with mock.patch.object(lc.subprocess, "run", return_value=_completed(1)), \
                mock.patch.object(lc.subprocess, "Popen"):
            with self.assertRaisesRegex(RuntimeError, "must live inside build context"):
                lc.build_image_if_needed(
                    image_tag="fairy:latest",
                    dockerfile=Path("/elsewhere/Containerfile"),
                    context_dir=Path("/tmp/ctx"), host=HOST,
                )


class SeccompProfileTests(unittest.TestCase):
    def test_hardened_profile_denies_namespaces_and_filters_clone(self) -> None:
        profile = {"defaultAction": "SCMP_ACT_ERRNO", "syscalls": [
            {"names": ["read", "clone", "unshare", "mount"], "action": "SCMP_ACT_ALLOW"},
            {"names": ["setns"], "action": "SCMP_ACT_ALLOW"},
        ]}
        hardened = lc.harden_seccomp_profile(profile)
        self.assertEqual("SCMP_ACT_ERRNO", hardened["defaultAction"])
        rules = {name: rule for rule in hardened["syscalls"] for name in rule["names"]}
        self.assertEqual({"read", "clone", "clone3"}, set(rules))
        self.assertEqual(
            [{"index": 0, "value": 0x7E020000, "valueTwo": 0,
              "op": "SCMP_CMP_MASKED_EQ"}],
            rules["clone"]["args"])
        self.assertEqual(("SCMP_ACT_ERRNO", 38),
                         (rules["clone3"]["action"], rules["clone3"]["errnoRet"]))
        self.assertEqual(["read", "clone", "unshare", "mount"],
                         profile["syscalls"][0]["names"])

    def test_install_hardens_the_hosts_default_and_replaces_the_file(self) -> None:
        default = json.dumps({"syscalls": [
            {"names": ["unshare", "write"], "action": "SCMP_ACT_ALLOW"}]}).encode()
        with mock.patch.object(lc, "run_on_remote_host", side_effect=[
                lc._CmdResult(0, default, b""), lc._CmdResult(0, b"", b"")]) as run:
            lc.install_seccomp_profile(HOST)
        read, write = run.call_args_list
        self.assertEqual((HOST, "cat", lc.HOST_DEFAULT_SECCOMP_PROFILE), read.args)
        self.assertEqual((HOST, "sh", "-c"), write.args[:3])
        self.assertIn(f"&& mv -f {lc.SECCOMP_PROFILE_PATH}.tmp "
                      f"{lc.SECCOMP_PROFILE_PATH}", write.args[3])
        written = json.loads(write.kwargs["input_bytes"])
        self.assertEqual(["write"], written["syscalls"][0]["names"])

    def test_install_fails_without_the_hosts_default(self) -> None:
        with mock.patch.object(lc, "run_on_remote_host",
                               return_value=lc._CmdResult(1, b"", b"No such file")):
            with self.assertRaisesRegex(lc.ContainerInfraError, "No such file"):
                lc.install_seccomp_profile(HOST)


class ReapStaleContainersTests(unittest.TestCase):
    def _reap(self, run_side_effect, **kw):
        with mock.patch.object(lc.subprocess, "run",
                               side_effect=run_side_effect) as run:
            n = lc.reap_stale_containers(
                HOST, images=["localhost/fairy-review:latest"],
                older_than="60m", **kw)
        return n, run

    def test_lists_stopped_old_containers_then_removes(self) -> None:
        calls = []

        def side_effect(argv, **kw):
            calls.append(argv[-1])
            if "podman ps" in argv[-1]:
                return _completed(0, stdout=b"aaa\nbbb\n")
            return _completed(0)

        n, _ = self._reap(side_effect)
        self.assertEqual(2, n)
        ps = calls[0]
        self.assertIn("ancestor=localhost/fairy-review:latest", ps)
        self.assertIn("until=60m", ps)
        self.assertIn("status=created", ps)
        self.assertIn("status=exited", ps)
        self.assertNotIn("status=running", ps)
        self.assertNotIn("status=paused", ps)
        self.assertIn("podman rm -f aaa bbb", calls[1])

    def test_no_matches_skips_rm(self) -> None:
        def side_effect(argv, **kw):
            return _completed(0, stdout=b"")

        n, run = self._reap(side_effect)
        self.assertEqual(0, n)
        self.assertEqual(1, run.call_count)  # ps only, no rm

    def test_list_failure_is_swallowed(self) -> None:
        def side_effect(argv, **kw):
            return _completed(1, stderr=b"boom")

        n, _ = self._reap(side_effect)
        self.assertEqual(0, n)  # best-effort, no raise


class ImageLabelTests(unittest.TestCase):
    def test_returns_label_value(self) -> None:
        with mock.patch.object(lc.subprocess, "run") as run:
            run.return_value = _completed(0, stdout=b"deadbeef\n")
            value = lc.image_label("fairy:latest", "fairy.containerfile-sha256", host=HOST)
        self.assertEqual("deadbeef", value)
        self.assertEqual(
            _ssh('podman image inspect --format '
                 "'{{ index .Config.Labels \"fairy.containerfile-sha256\" }}' fairy:latest"),
            run.call_args.args[0],
        )

    def test_none_when_image_absent(self) -> None:
        with mock.patch.object(lc.subprocess, "run") as run:
            run.return_value = _completed(1, stderr=b"no such image")
            self.assertIsNone(lc.image_label("nope:tag", "k", host=HOST))

    def test_none_when_label_empty(self) -> None:
        with mock.patch.object(lc.subprocess, "run") as run:
            run.return_value = _completed(0, stdout=b"\n")
            self.assertIsNone(lc.image_label("fairy:latest", "k", host=HOST))


class ContainerStateHarness:
    """Gives each test its own copy of podman_host's process-wide record
    of the containers it started, and its own owner files."""

    def setUp(self) -> None:
        cache = tempfile.TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        self.cache_dir = Path(cache.name)
        for name, value in (("_running", {}), ("_paused", set()),
                            ("_frozen", False), ("_owner_locks", {}),
                            ("default_cache_path", self.cache_dir.joinpath)):
            patcher = mock.patch.object(lc, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def record_podman(self) -> list[tuple[str, ...]]:
        """Stand in for ``ssh host podman ...``: record each call's arguments
        and hand out cid1, cid2, ... to ``run``; returns the record."""
        started = iter(range(1, 100))
        calls: list[tuple[str, ...]] = []

        def fake_podman(host, *args, timeout_s=60.0):
            calls.append(args)
            cid = f"cid{next(started)}\n" if args[0] == "run" else ""
            return lc._CmdResult(returncode=0, stdout=cid.encode(), stderr=b"")

        patcher = mock.patch.object(lc, "_podman", side_effect=fake_podman)
        patcher.start()
        self.addCleanup(patcher.stop)
        return calls


class StartStopContainerTests(ContainerStateHarness, unittest.TestCase):
    def test_start_passes_resource_limits_and_returns_handle(self) -> None:
        with mock.patch.object(lc.subprocess, "run") as run:
            run.return_value = _completed(0, stdout=b"deadbeef0123\n")
            handle = lc.start_ephemeral_container(
                image="fairy:latest", host=HOST,
                network="fairy-isolated", memory="2g", cpus="1",
            )
        argv = run.call_args.args[0]
        self.assertEqual(SSH_PREFIX, argv[:len(SSH_PREFIX)])
        remote = argv[-1]
        for token in ("podman run -d --rm", "--network=fairy-isolated",
                      "--memory=2g", "--cpus=1",
                      f"--pids-limit={lc.CONTAINER_PIDS_LIMIT}",
                      "--security-opt=no-new-privileges",
                      f"--security-opt=seccomp={lc.SECCOMP_PROFILE_PATH}",
                      "--userns=nomap",
                      "--stop-timeout=0",
                      "fairy:latest sleep infinity"):
            self.assertIn(token, remote)
        # No `-w`: the image's WORKDIR sets the cwd; podman 4.9.3 rejects
        # `run --workdir` on the WORKDIR-created dir (see start_ephemeral_container).
        self.assertNotIn("-w", remote.split())
        self.assertEqual("deadbeef0123", handle.container_id)
        self.assertEqual("fairy:latest", handle.image)
        self.assertEqual("fairy-isolated", handle.network)
        self.assertEqual(HOST, handle.host)

    def test_start_omits_network_when_unset(self) -> None:
        for network in (None, ""):
            with mock.patch.object(lc.subprocess, "run") as run:
                run.return_value = _completed(0, stdout=b"deadbeef0123\n")
                handle = lc.start_ephemeral_container(
                    image="fairy:latest", host=HOST, network=network,
                )
            self.assertNotIn("--network", run.call_args.args[0][-1])
            self.assertEqual(network, handle.network)

    def test_start_raises_on_empty_id(self) -> None:
        with mock.patch.object(lc.subprocess, "run") as run:
            run.return_value = _completed(0, stdout=b"   \n")
            with self.assertRaisesRegex(RuntimeError, "empty container id"):
                lc.start_ephemeral_container(image="x", host=HOST, network="n")

    def test_stop_calls_rm_force_and_swallows_already_gone(self) -> None:
        handle = lc.ContainerHandle(container_id="cidcidcid", image="x",
                                    network="n", host=HOST)
        with mock.patch.object(lc.subprocess, "run") as run:
            run.return_value = _completed(1, stderr=b"no such container")
            lc.stop_container(handle)
        self.assertEqual(_ssh("podman rm -f cidcidcid"), run.call_args.args[0])

    def test_the_listener_hears_the_hosts_with_running_containers(self) -> None:
        self.record_podman()
        heard: list[list[str]] = []
        with mock.patch.object(lc, "_container_hosts_listener", heard.append):
            first = lc.start_ephemeral_container(image="i", host=HOST)
            second = lc.start_ephemeral_container(
                image="i", host=lc.RemoteHost("fairy@h", port=2222))
            lc.pause_container(first)
            lc.stop_container(second)
        self.assertEqual(
            [["fairy@h"], ["fairy@h", "fairy@h:2222"], ["fairy@h:2222"], []], heard)

    def test_a_container_that_cannot_be_paused_is_removed(self) -> None:
        handle = lc.ContainerHandle(container_id="cid1", image="x",
                                    network=None, host=HOST)
        with mock.patch.object(lc.subprocess, "run") as run:
            run.side_effect = [
                _completed(125, stderr=b"Error: OCI runtime error: crun: freeze"),
                _completed(0),
            ]
            lc.pause_container(handle)
        self.assertEqual([_ssh("podman pause cid1"), _ssh("podman rm -f cid1")],
                         [c.args[0] for c in run.call_args_list])


class PauseContainerTests(ContainerStateHarness, unittest.TestCase):
    def _channel(self, handle) -> subprocess.Popen:
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.addCleanup(proc.kill)
        return lc.track_exec_channel(handle, proc)

    def test_pause_kills_the_exec_channels_and_stop_keeps_the_container(self) -> None:
        podman_calls = self.record_podman()
        handle = lc.start_ephemeral_container(image="i", host=HOST)
        channel = self._channel(handle)
        lc.pause_container(handle)
        lc.stop_container(handle)
        self.assertIsNotNone(channel.wait(timeout=5))
        self.assertEqual(("pause", "cid1"), podman_calls[-1])

    def test_a_channel_opened_after_the_pause_is_killed(self) -> None:
        self.record_podman()
        handle = lc.start_ephemeral_container(image="i", host=HOST)
        lc.pause_container(handle)
        self.assertIsNotNone(self._channel(handle).wait(timeout=5))

    def test_pause_all_covers_running_and_later_started_containers(self) -> None:
        podman_calls = self.record_podman()
        lc.start_ephemeral_container(image="i", host=HOST)
        lc.stop_container(lc.start_ephemeral_container(image="i", host=HOST))
        lc.pause_all_containers()
        lc.start_ephemeral_container(image="i", host=HOST)
        self.assertEqual([("pause", "cid1"), ("pause", "cid3")],
                         [call for call in podman_calls if call[0] == "pause"])


    def test_stop_all_removes_the_running_containers_only(self) -> None:
        podman_calls = self.record_podman()
        lc.start_ephemeral_container(image="i", host=HOST)
        lc.stop_container(lc.start_ephemeral_container(image="i", host=HOST))
        lc.pause_container(lc.start_ephemeral_container(image="i", host=HOST))
        lc.start_ephemeral_container(image="i", host=HOST)
        del podman_calls[:]
        lc.stop_all_containers()
        self.assertEqual([("rm", "-f", "cid1"), ("rm", "-f", "cid4")], podman_calls)

class OrphanReaperTests(ContainerStateHarness, unittest.TestCase):
    def _owner_file(self, token: str) -> Path:
        owners = self.cache_dir / "container-owners" / "fairy@h_None"
        owners.mkdir(parents=True, exist_ok=True)
        (owners / token).touch()
        return owners / token

    def test_start_labels_the_container_with_this_process_as_live_owner(self) -> None:
        with mock.patch.object(lc.subprocess, "run") as run:
            run.return_value = _completed(0, stdout=b"cid1\n")
            lc.start_ephemeral_container(image="i", host=HOST)
        self.assertIn(f"--label=fairy.owner={lc._owner_token}", run.call_args.args[0][-1])
        with open(self._owner_file(lc._owner_token)) as owner:
            with self.assertRaises(BlockingIOError):
                lc.fcntl.flock(owner, lc.fcntl.LOCK_EX | lc.fcntl.LOCK_NB)

    def test_reap_removes_the_unpaused_containers_of_ended_owners_only(self) -> None:
        ended = self._owner_file("ended")
        live = self._owner_file("live")
        with open(live) as live_lock:
            lc.fcntl.flock(live_lock, lc.fcntl.LOCK_EX)
            with mock.patch.object(lc.subprocess, "run") as run:
                run.side_effect = [
                    _completed(0, stdout=b"9a08d25162b4 running\n556afeed22c3 paused\n"),
                    _completed(0),
                ]
                lc.reap_orphaned_containers(HOST)
        self.assertEqual(
            [_ssh("podman ps -a --filter label=fairy.owner=ended --format "
                  "'{{.ID}} {{.State}}'"),
             _ssh("podman rm -f 9a08d25162b4")],
            [c.args[0] for c in run.call_args_list])
        self.assertFalse(ended.exists())
        self.assertTrue(live.exists())

    def test_reap_leaves_a_host_that_does_not_answer_for_a_later_run(self) -> None:
        ended = [self._owner_file("ended1"), self._owner_file("ended2")]
        with mock.patch.object(lc.subprocess, "run",
                               side_effect=subprocess.TimeoutExpired("ssh", 60)) as run, \
                mock.patch.object(lc, "_ssh_reaches", return_value=False):
            with self.assertLogs(lc.logger, "WARNING") as logs:
                lc.reap_orphaned_containers(HOST)
        self.assertEqual(1, run.call_count)
        self.assertTrue(all(owner.exists() for owner in ended))
        self.assertRegex(logs.output[-1], "skipping fairy@h, it does not answer")


class CopyAndOpenShellTests(unittest.TestCase):
    def test_copy_into_container_mkdirs_then_streams_tar(self) -> None:
        handle = lc.ContainerHandle(container_id="cid", image="i", network=None, host=HOST)
        popen_argvs: list = []

        def fake_popen(argv, **_kw):
            popen_argvs.append(argv)
            if "mkdir" in argv[-1]:
                return _StreamPopen(b"")
            return _FakePopen(argv, rc=0)

        with mock.patch.object(lc.subprocess, "Popen", side_effect=fake_popen):
            lc.copy_into_container(handle, Path("/x/agent.py"), "/work/.fairy")
        self.assertEqual(_ssh("podman exec cid mkdir -p /work/.fairy"), popen_argvs[0])
        self.assertEqual(["tar", "-b", "1", "-C", "/x", "-cf", "-", "agent.py"], popen_argvs[1])
        self.assertEqual(_ssh("podman cp - cid:/work/.fairy"), popen_argvs[2])

    def test_copied_tar_stream_ends_at_the_end_of_archive_marker(self) -> None:
        handle = lc.ContainerHandle(container_id="cid", image="i", network=None, host=HOST)
        real_popen = subprocess.Popen
        with tempfile.TemporaryDirectory() as scratch:
            local = Path(scratch) / "agent.md"
            local.write_bytes(b"x" * 30000)
            stream = Path(scratch) / "stream.tar"

            def popen(argv, **kw):
                if "mkdir" in argv[-1]:
                    return _StreamPopen(b"")
                if argv[0] != "tar":
                    argv = [sys.executable, "-c",
                            "import sys; open(sys.argv[1], 'wb').write(sys.stdin.buffer.read())",
                            str(stream)]
                return real_popen(argv, **kw)

            with mock.patch.object(lc.subprocess, "Popen", side_effect=popen):
                lc.copy_into_container(handle, local, "/work/.grok-run")
            self.assertEqual(512 + 59 * 512 + 2 * 512, stream.stat().st_size)

    def test_copy_raises_when_cp_fails_every_attempt(self) -> None:
        handle = lc.ContainerHandle(container_id="cid", image="i", network=None, host=HOST)
        cp_argvs: list = []

        def fake_popen(argv, **_kw):
            if "mkdir" in argv[-1]:
                return _StreamPopen(b"")
            if argv[0] != "tar":
                cp_argvs.append(argv)
            return _FakePopen(argv, rc=1, comm=(b"", b"cp boom"))

        with mock.patch.object(lc.subprocess, "Popen", side_effect=fake_popen), \
                mock.patch.object(lc.time, "sleep") as sleep:
            with self.assertRaisesRegex(RuntimeError, "cp boom"):
                lc.copy_into_container(handle, Path("/x/agent.py"), "/work/.fairy",
                                       attempts=3)
        self.assertEqual(3, len(cp_argvs))
        self.assertEqual(2, sleep.call_count)

    def test_copy_retries_cp_after_a_failure(self) -> None:
        handle = lc.ContainerHandle(container_id="cid", image="i", network=None, host=HOST)
        cp_results = iter([1, 0])

        def fake_popen(argv, **_kw):
            if "mkdir" in argv[-1]:
                return _StreamPopen(b"")
            if argv[0] == "tar":
                return _FakePopen(argv, rc=0)
            return _FakePopen(argv, rc=next(cp_results),
                              comm=(b"", b"io: read/write on closed pipe"))

        with mock.patch.object(lc.subprocess, "Popen", side_effect=fake_popen), \
                mock.patch.object(lc.time, "sleep") as sleep:
            lc.copy_into_container(handle, Path("/x/agent.py"), "/work/.fairy")
        self.assertEqual(1, sleep.call_count)
        self.assertEqual([], list(cp_results))

    def test_open_container_shell_builds_ssh_exec_argv(self) -> None:
        handle = lc.ContainerHandle(container_id="cid", image="i", network=None, host=HOST)
        captured: dict = {}

        class _FakeSession:
            _proc = None

            def __init__(self, argv, **kw):
                captured["argv"] = argv
                captured["kw"] = kw

            def start(self):
                return self

        with mock.patch.object(lc, "ContainerShellSession", _FakeSession):
            lc.open_container_shell(handle, "/work/.fairy/fairy_agent.py",
                                    max_output_bytes=4096)
        self.assertEqual(_ssh("podman exec -i cid python3 /work/.fairy/fairy_agent.py"),
                         captured["argv"])
        self.assertEqual(4096, captured["kw"]["max_output_bytes"])


class _SessionHarness:
    """Shared driver: a real ContainerShellSession over a pipe subprocess."""

    def _session(self, argv, **kw) -> lc.ContainerShellSession:
        s = lc.ContainerShellSession(argv, **kw).start()
        self.addCleanup(s.close)
        return s

    def _agent(self, **kw) -> lc.ContainerShellSession:
        return self._session([sys.executable, str(AGENT)], **kw)


class ContainerShellSessionTests(_SessionHarness, unittest.TestCase):
    """Drive the real fairy_agent over a pipe (argv = python3 agent)."""

    def test_exec_returns_execresult(self) -> None:
        r = self._agent().exec("echo hi")
        self.assertEqual(0, r.exit_code)
        self.assertEqual("hi\n", r.stdout)
        self.assertFalse(r.stdout_truncated)

    def test_one_process_serves_many_execs(self) -> None:
        s = self._agent()
        self.assertEqual("a\n", s.exec("echo a").stdout)
        self.assertEqual(7, s.exec("exit 7").exit_code)
        self.assertEqual("b\n", s.exec("echo b").stdout)

    def test_cwd_and_stderr(self) -> None:
        r = self._agent().exec("pwd; echo e >&2", cwd="/tmp")
        self.assertEqual("/tmp\n", r.stdout)
        self.assertEqual("e\n", r.stderr)

    def test_truncation_flag(self) -> None:
        s = self._agent(max_output_bytes=512)
        r = s.exec("yes ABCDEFGH | head -c 50000")
        self.assertTrue(r.stdout_truncated)
        self.assertLessEqual(len(r.stdout), 512)

    def test_command_timeout_is_124_and_channel_survives(self) -> None:
        s = self._agent()
        self.assertEqual(124, s.exec("sleep 30", timeout_s=0.5).exit_code)
        self.assertEqual("ok\n", s.exec("echo ok").stdout)

    def test_channel_eof_raises(self) -> None:
        s = self._session([sys.executable, "-c", "import sys; sys.stdin.readline()"])
        with self.assertRaises(RuntimeError):
            s.exec("echo hi")

    def test_unresponsive_agent_times_out(self) -> None:
        s = self._session(
            [sys.executable, "-c", "import sys,time; sys.stdin.readline(); time.sleep(30)"]
        )
        with mock.patch.object(lc, "HOST_RESPONSE_MARGIN_S", 0.3):
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                s.exec("echo hi", timeout_s=0.1)


class HostileFrameTests(_SessionHarness, unittest.TestCase):
    """Frames a compromised container can inject into the agent's stdout
    (PR-derived code shares the container and can open the agent's
    ``/proc/<pid>/fd/1``). The host must reject each with a clean
    RuntimeError and a dead channel -- never crash with a raw parse error
    or interpret the forged frame."""

    def _evil(self, payload: bytes, **kw) -> lc.ContainerShellSession:
        code = ("import sys\n"
                "sys.stdin.readline()\n"
                f"sys.stdout.buffer.write({payload!r})\n"
                "sys.stdout.buffer.flush()\n"
                "sys.stdin.read()\n")
        return self._session([sys.executable, "-c", code], **kw)

    def _assert_rejected(self, payload: bytes, **kw) -> None:
        s = self._evil(payload, **kw)
        with self.assertRaisesRegex(RuntimeError, "protocol"):
            s.exec("echo hi")
        with self.assertRaisesRegex(RuntimeError, "closed"):
            s.exec("echo again")

    def test_not_json(self) -> None:
        self._assert_rejected(b"segfault: core dumped\n")

    def test_invalid_utf8(self) -> None:
        self._assert_rejected(b'\xff\xfe{"id": 0}\n')

    def test_non_object_frames(self) -> None:
        for payload in (b"[1, 2, 3]\n", b'"a string"\n', b"null\n", b"7\n"):
            with self.subTest(payload=payload):
                self._assert_rejected(payload)

    def test_forged_id_desyncs(self) -> None:
        self._assert_rejected(b'{"id": 7, "exit_code": 0}\n')

    def test_missing_fields(self) -> None:
        self._assert_rejected(b'{"id": 0}\n')

    def test_wrong_typed_exit_code(self) -> None:
        self._assert_rejected(
            b'{"id": 0, "exit_code": {"a": 1}, "stdout_b64": "", '
            b'"stderr_b64": "", "stdout_truncated": false, '
            b'"stderr_truncated": false}\n')

    def test_infinite_exit_code(self) -> None:
        # 1e999 parses as float inf; int(inf) is OverflowError, which must
        # not escape raw.
        self._assert_rejected(
            b'{"id": 0, "exit_code": 1e999, "stdout_b64": "", '
            b'"stderr_b64": "", "stdout_truncated": false, '
            b'"stderr_truncated": false}\n')

    def test_huge_int_literal(self) -> None:
        # Overflows the int digit limit inside json.loads itself.
        self._assert_rejected(
            b'{"id": 0, "exit_code": ' + b"9" * 5000 + b'}\n')

    def test_bad_base64(self) -> None:
        self._assert_rejected(
            b'{"id": 0, "exit_code": 0, "stdout_b64": "A", '
            b'"stderr_b64": "", "stdout_truncated": false, '
            b'"stderr_truncated": false}\n')

    def test_oversized_frame(self) -> None:
        s = self._evil(b"A" * 70_000, max_output_bytes=1024)
        with self.assertRaisesRegex(RuntimeError, "exceeds"):
            s.exec("echo hi")

    def test_nonfinite_duration_is_replaced(self) -> None:
        s = self._evil(
            b'{"id": 0, "exit_code": 0, "stdout_b64": "aGk=", '
            b'"stderr_b64": "", "stdout_truncated": false, '
            b'"stderr_truncated": false, "duration_s": NaN}\n')
        r = s.exec("echo hi")
        self.assertEqual("hi", r.stdout)
        self.assertTrue(math.isfinite(r.duration_s))


class _StreamPopen:
    """subprocess.Popen stand-in whose stdout serves fixed bytes."""

    def __init__(self, stdout: bytes, rc: int = 0, stderr: bytes = b"") -> None:
        self.stdout = io.BytesIO(stdout)
        self.stderr = io.BytesIO(stderr)
        self._rc = rc
        self.returncode: int | None = None

    def wait(self, timeout=None):  # noqa: ARG002
        self.returncode = self._rc
        return self._rc

    def poll(self):
        return self.returncode

    def kill(self) -> None:
        self.returncode = self._rc


if __name__ == "__main__":
    unittest.main()
