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


forge_gcli.gcli_api: a gateway error (502/503/504) is retried, any
other gcli failure raises at once.
"""

import subprocess
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import common
import forge_gcli


def _gcli_reply(returncode: int, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


def _gcli_failure(code: int) -> subprocess.CompletedProcess:
    return _gcli_reply(1, stderr="gcli: error: failed to fetch data: request to"
                       f" https://forge.example/api/v1/repos/o/r/pulls failed with code {code}")


class GcliApiRetryTests(unittest.TestCase):
    def _gcli_api(self, *replies: subprocess.CompletedProcess) -> tuple[object, mock.Mock, mock.Mock]:
        args = types.SimpleNamespace(gcli_account=None, forge_type="forgejo", verbose=0)
        with mock.patch.object(forge_gcli, "run_gcli", side_effect=list(replies)) as run, \
                mock.patch.object(common.time, "sleep") as sleep:
            return forge_gcli.gcli_api(args, "/repos/o/r/pulls"), run, sleep

    def test_gateway_errors_are_retried(self) -> None:
        data, run, sleep = self._gcli_api(_gcli_failure(502), _gcli_failure(504), _gcli_reply(0, "[1]"))
        self.assertEqual(data, [1])
        self.assertEqual(run.call_count, 3)
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [15, 30])

    def test_other_errors_raise_at_once(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "code 404"):
            self._gcli_api(_gcli_failure(404))


if __name__ == "__main__":
    unittest.main()
