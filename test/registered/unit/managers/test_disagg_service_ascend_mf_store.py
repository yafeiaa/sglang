"""Unit tests for Ascend MF store creation gating."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.managers.disagg_service import _should_create_ascend_mf_store
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-c-test-cpu")


class TestAscendMfCreateStoreGate(CustomTestCase):
    def _args(self, node_rank: int = 0):
        return SimpleNamespace(node_rank=node_rank)

    def test_auto_creates_on_rank0(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ASCEND_MF_CREATE_STORE", None)
            self.assertTrue(_should_create_ascend_mf_store(self._args(0)))
            self.assertFalse(_should_create_ascend_mf_store(self._args(1)))

    def test_force_create(self):
        with patch.dict(os.environ, {"ASCEND_MF_CREATE_STORE": "1"}):
            self.assertTrue(_should_create_ascend_mf_store(self._args(1)))

    def test_force_skip(self):
        with patch.dict(os.environ, {"ASCEND_MF_CREATE_STORE": "0"}):
            self.assertFalse(_should_create_ascend_mf_store(self._args(0)))

    def test_invalid_falls_back_to_auto(self):
        with patch.dict(os.environ, {"ASCEND_MF_CREATE_STORE": "weird"}):
            self.assertTrue(_should_create_ascend_mf_store(self._args(0)))
            self.assertFalse(_should_create_ascend_mf_store(self._args(1)))


if __name__ == "__main__":
    unittest.main()
