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

CliContainer: ``podman exec`` argv construction over RemoteHost ssh, and
the harness the CLI reviewer tests share: FakeCliContainer, a role,
machines and make_ctx."""

import io
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import podman_host
import cli_container
from cli_container import CliContainer, CliShellRelay
from test_podman_host import ContainerStateHarness
from common import EXIT_REVIEW_STOPPED_BY_HALT_FILE
from llm_review_api import ReviewContext, RoleSpec

HOST = podman_host.RemoteHost("fairy@box", identity="/id")

MACHINES = (
    podman_host.parse_shell_host("fairy@h1"),
    podman_host.parse_shell_host("arm64=fairy@h2"),
)

ROLE = RoleSpec(
    name="review",
    schema={"name": "review", "strict": True, "schema": {
        "type": "object",
        "properties": {"classification": {"type": "string"},
                       "message": {"type": "string"}},
        "required": ["classification", "message"],
    }},
    user_texts=lambda ctx: ["Review the following PR.", "Trailing note."],
    validate=lambda obj: dict(obj),
)


def make_ctx(**kwargs) -> ReviewContext:
    defaults = dict(
        request={"pull_request": {"number": 7, "title": "t"}},
        patch_text="the patch", patch_truncated=False, source_bundle=None,
        source_files=[], source_notes=[], reviewer_username="fairy",
        ci_triage_mode=False, repo_roots=[], repo_mount_paths=["/work/ffmpeg"],
        machines=MACHINES,
        open_shell=lambda label: (
            mock.Mock(spec=podman_host.ContainerShellSession), ""),
    )
    defaults.update(kwargs)
    return ReviewContext(**defaults)


class FakeCliContainer:
    """Stand-in for CliContainer: records podman-cp'd files and the CLI
    argv, returns canned run output / last message. ``on_run`` fires inside
    run() for concurrency-slot tests."""

    def __init__(self, run_result, last_message, on_run=None,
                 refreshed_auth=None, credential_name="auth.json",
                 later_run_results=(), last_line=""):
        self._last_line = last_line
        self._run_result = run_result
        self._later_run_results = list(later_run_results)  # answers to the execs after the first, in order
        self._last_message = last_message
        self.on_run = on_run
        # harness knob: read_file(<credential>) returns this instead of the copied credential
        self._refreshed_auth = refreshed_auth
        self._credential_name = credential_name
        self.copied = {}       # basename -> local text content
        self.run_cmds = []     # every exec'd argv, in order
        self.dest_dirs = {}
        self.cmd = None
        self.input_text = None
        self.env = None
        self.stopped = False
        self.read_file_calls = []  # (path, kwargs) per read_file

    def start(self):
        return self

    def put_file(self, local, dest_dir, **kw):
        p = Path(local)
        self.dest_dirs[p.name] = dest_dir
        try:
            self.copied[p.name] = p.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            self.copied[p.name] = None

    def run(self, cmd, *, input_text=None, env=None, timeout_s=None):
        self.run_cmds.append(cmd)
        if len(self.run_cmds) > 1:
            return self._later_run_results.pop(0)
        self.cmd = cmd
        self.input_text = input_text
        self.env = env
        if self.on_run is not None:
            self.on_run()
        return self._run_result

    def read_file(self, path, **kw):
        if self.stopped:
            raise RuntimeError("container not started")
        self.read_file_calls.append((path, kw))
        if path.endswith(self._credential_name):
            if self._refreshed_auth is not None:
                return self._refreshed_auth
            return self.copied.get(self._credential_name)
        return self._last_message

    def last_line(self, containing, path_glob, **kw):
        self.read_file_calls.append((path_glob, kw))
        return self._last_line

    def stop(self):
        self.stopped = True


class ExecArgvTests(unittest.TestCase):
    def _container(self):
        c = CliContainer(image="localhost/fairy-codex:latest", host=HOST)
        c.handle = podman_host.ContainerHandle(
            container_id="abc123", image="img", network=None, host=HOST)
        return c

    def test_exec_argv_wraps_podman_exec_over_ssh(self) -> None:
        argv = self._container().exec_argv(["codex", "--version"])
        self.assertEqual("ssh", argv[0])
        self.assertIn("fairy@box", argv)
        self.assertIn("-i", argv)  # ssh identity flag
        self.assertIn("/id", argv)
        # RemoteHost shlex-joins the remote command into the final arg.
        self.assertEqual("podman exec abc123 codex --version", argv[-1])

    def test_interactive_and_env_flags(self) -> None:
        argv = self._container().exec_argv(
            ["codex", "exec", "-"], interactive=True,
            env={"CODEX_HOME": "/work/.codex-home"},
        )
        self.assertEqual(
            "podman exec -i -e CODEX_HOME=/work/.codex-home abc123 "
            "codex exec -",
            argv[-1],
        )

    def test_exec_argv_joins_the_remote_command(self) -> None:
        argv = self._container().exec_argv(["cat", "/work/.codex-run/out.json"])
        self.assertEqual(
            "podman exec abc123 cat /work/.codex-run/out.json", argv[-1])

    def test_read_file_heads_under_the_same_cap_on_both_sides(self) -> None:
        c = self._container()
        with mock.patch.object(cli_container, "run_on_remote_host") as run:
            run.return_value = mock.Mock(returncode=0, stdout=b"{}")
            self.assertEqual(
                "{}", c.read_file("/work/.codex-run/last_message.json",
                                  max_bytes=1024))
        run.assert_called_once_with(
            HOST, "podman", "exec", "abc123", "head", "-c", "1024",
            "/work/.codex-run/last_message.json", timeout_s=60.0,
            max_output_bytes=1024)

    def test_last_line_greps_under_the_same_cap_on_both_sides(self) -> None:
        c = self._container()
        with mock.patch.object(cli_container, "run_on_remote_host") as run:
            run.return_value = mock.Mock(returncode=0, stdout=b'{"used_percent": 1}\n')
            self.assertEqual(
                '{"used_percent": 1}\n',
                c.last_line('"used_percent"', "/work/sessions/*/rollout-*.jsonl",
                            max_bytes=1024))
        run.assert_called_once_with(
            HOST, "podman", "exec", "abc123", "sh", "-c",
            'grep -hF -- "$0" /work/sessions/*/rollout-*.jsonl | tail -n 1 | head -c 1024',
            '"used_percent"', timeout_s=60.0, max_output_bytes=1024)

    def test_exec_before_start_is_error(self) -> None:
        c = CliContainer(image="img", host=HOST)
        with self.assertRaises(RuntimeError):
            c.exec_argv(["codex"])


class KillRunTests(unittest.TestCase):
    def setUp(self) -> None:
        self.container = CliContainer(image="img", host=HOST)
        self.container.handle = podman_host.ContainerHandle(
            container_id="cid", image="img", network=None, host=HOST)

    def _kill_during_run(self, **kill_effect) -> tuple[mock.Mock, mock.Mock]:
        with mock.patch.object(cli_container, "run_on_remote_host",
                               **kill_effect) as kill, \
                mock.patch.object(cli_container, "stop_container") as stop, \
                mock.patch.object(cli_container.subprocess, "Popen",
                                  return_value=_FakeProc(
                                      b"", on_communicate=self.container.kill_run)):
            self.container.run(["codex"])
        return kill, stop

    def test_kill_during_a_run_spares_pid_1_and_the_container(self) -> None:
        for rc in (0, 1):
            with self.subTest(rc=rc):
                kill, stop = self._kill_during_run(
                    return_value=mock.Mock(returncode=rc))
                kill.assert_called_once_with(
                    HOST, "podman", "exec", "cid", "sh", "-c", "kill -KILL -1",
                    timeout_s=60.0,
                    max_output_bytes=cli_container.CONTAINER_EXEC_OUTPUT_CAP)
                stop.assert_not_called()

    def test_failed_kill_removes_the_container(self) -> None:
        for effect in (
                {"return_value": mock.Mock(returncode=125)},
                {"side_effect": podman_host.HostUnresponsive(
                    "fairy@h did not answer within 60s: podman exec")},
                {"side_effect": cli_container.ContainerInfraError("flooded")}):
            with self.subTest(effect=effect):
                self.setUp()
                _, stop = self._kill_during_run(**effect)
                stop.assert_called_once()

    def test_no_kill_outside_a_run(self) -> None:
        with mock.patch.object(cli_container, "run_on_remote_host") as kill:
            self.assertFalse(self.container.kill_run())
        kill.assert_not_called()

    def test_stop_removes_the_container_once(self) -> None:
        with mock.patch.object(cli_container, "stop_container") as stop:
            self.container.stop()
            self.container.stop()
        stop.assert_called_once()


class RunTests(ContainerStateHarness, unittest.TestCase):
    def test_pausing_the_container_ends_a_cli_agent_that_never_returns(self) -> None:
        self.record_podman()
        c = CliContainer(image="img", host=HOST)
        cli_agent = [sys.executable, "-c", "import time; time.sleep(60)"]
        with mock.patch.object(c, "exec_argv", return_value=cli_agent):
            c.start()
            pause = threading.Timer(0.5, podman_host.pause_container, [c.handle])
            pause.start()
            started = time.monotonic()
            proc = c.run(["codex", "exec"], input_text="prompt")
            pause.join()
        self.assertLess(time.monotonic() - started, 30)
        self.assertNotEqual(0, proc.returncode)

    def test_a_run_whose_ssh_lost_the_host_raises_host_unresponsive(self) -> None:
        self.record_podman()
        c = CliContainer(image="img", host=HOST)
        ssh_error = [sys.executable, "-c", "raise SystemExit(255)"]
        with mock.patch.object(c, "exec_argv", return_value=ssh_error), \
                mock.patch.object(podman_host, "_ssh_reaches", return_value=False):
            c.start()
            with self.assertRaisesRegex(podman_host.HostUnresponsive,
                                        "^ssh cannot reach fairy@box: "):
                c.run(["grok"], input_text="prompt")

    def test_a_run_ending_in_status_255_on_a_reachable_host_returns(self) -> None:
        self.record_podman()
        c = CliContainer(image="img", host=HOST)
        status_255 = [sys.executable, "-c", "raise SystemExit(255)"]
        with mock.patch.object(c, "exec_argv", return_value=status_255), \
                mock.patch.object(podman_host, "_ssh_reaches", return_value=True):
            c.start()
            self.assertEqual(255, c.run(["grok"], input_text="prompt").returncode)


class _FakeProc:
    def __init__(self, stderr_bytes: bytes, on_communicate=lambda: None):
        self.stderr = io.BytesIO(stderr_bytes)
        self.stdin = io.BytesIO()
        self.stdout = io.BytesIO()
        self.killed = False
        self.args = []
        self.returncode = None
        self._on_communicate = on_communicate

    def kill(self):
        self.killed = True

    def wait(self, timeout=None):
        return 0

    def communicate(self, input=None, timeout=None):
        self._on_communicate()
        return "", ""

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


class RelayReadinessTests(unittest.TestCase):
    """CliShellRelay.start scans stderr for RELAY-READY past ssh/podman
    warning lines instead of trusting the first line."""

    def _relay(self):
        c = CliContainer(image="img", host=HOST)
        c.handle = podman_host.ContainerHandle(
            container_id="abc", image="img", network=None, host=HOST)
        return CliShellRelay(
            c, relay_container_path="/work/.codex-run/relay.py",
            machine_labels=("x86_64",), open_shell=lambda label: (None, ""),
            max_timeout_s=60.0, socket_path="/work/.codex-run/shell.sock")

    def _start_with_stderr(self, stderr_bytes):
        relay = self._relay()
        proc = _FakeProc(stderr_bytes)
        with mock.patch.object(cli_container.subprocess, "Popen",
                               return_value=proc), \
                mock.patch.object(cli_container, "serve_dispatch"):
            relay.start(ready_timeout_s=5.0)
        return relay, proc

    def test_ready_after_warning_line(self) -> None:
        # ssh prints a host-key warning before relay.py's marker.
        relay, proc = self._start_with_stderr(
            b"Warning: Permanently added 'box' to known hosts.\n"
            b"RELAY-READY\n")
        self.assertIsNotNone(relay._thread)  # dispatch started -> ready seen

    def test_ready_scan_buffer_is_capped(self) -> None:
        noise = (b"x" * 20000 + b"\n") * 10
        relay, proc = self._start_with_stderr(noise + b"RELAY-READY\n")
        self.assertIsNotNone(relay._thread)  # marker still seen
        self.assertLessEqual(sum(map(len, relay._ready_lines)), 2 * 65536)

    def test_dead_relay_raises_not_hangs(self) -> None:
        relay = self._relay()
        proc = _FakeProc(b"some podman error\n")  # EOF, no RELAY-READY
        with mock.patch.object(cli_container.subprocess, "Popen",
                               return_value=proc), \
                mock.patch.object(cli_container, "serve_dispatch"):
            with self.assertRaisesRegex(RuntimeError, "relay failed to start"):
                relay.start(ready_timeout_s=5.0)
        self.assertTrue(proc.killed)


class RelayCancelTests(unittest.TestCase):
    def _serve(self, dispatch_effect, *, stopping=False) -> CliShellRelay:
        relay = CliShellRelay(
            mock.Mock(), relay_container_path="/work/.codex-run/relay.py",
            machine_labels=("x86_64",), open_shell=lambda label: (None, ""),
            max_timeout_s=60.0, socket_path="/work/.codex-run/shell.sock")
        relay._proc = _FakeProc(b"")
        relay._stopping = stopping
        with mock.patch.object(cli_container, "serve_dispatch",
                               side_effect=dispatch_effect):
            relay._serve()
        return relay

    def test_cancel_at_a_shell_call_kills_the_cli_agent_and_keeps_the_container(self) -> None:
        container = self._serve(SystemExit).container
        container.kill_run.assert_called_once()
        container.stop.assert_not_called()

    def test_a_halt_leaves_the_cli_agent_container_to_the_halt_pause(self) -> None:
        container = self._serve(SystemExit(EXIT_REVIEW_STOPPED_BY_HALT_FILE)).container
        container.kill_run.assert_not_called()
        container.stop.assert_not_called()

    def test_eof_after_stop_stops_nothing(self) -> None:
        relay = self._serve(None, stopping=True)
        relay.container.kill_run.assert_not_called()
        relay.raise_if_channel_lost()

    def test_eof_before_stop_kills_the_run_as_a_lost_channel(self) -> None:
        relay = self._serve(None)
        relay.container.kill_run.assert_called_once()
        relay.container.stop.assert_not_called()
        with self.assertRaises(podman_host.ContainerInfraError):
            relay.raise_if_channel_lost()

    def test_closed_relay_pipe_neither_raises_nor_stops(self) -> None:
        """A shell call that outlives the CLI agent writes its response to the
        stopped relay's closed stdin; the dispatch thread must end quietly
        instead of dying with the traceback seen in production 2026-08-14."""
        self._serve(ValueError("write to closed file")).container.kill_run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
