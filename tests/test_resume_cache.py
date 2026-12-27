"""Regression tests for selective branch resume cache eligibility and cancellation."""
from types import SimpleNamespace
from unittest import TestCase

from worker.resume_cache import (
    check_resume_allowed,
    install_branch_wrappers,
    mark_mission_cancelled,
)


class ResumeCacheTests(TestCase):
    def test_only_success_and_completed_are_reused_not_partial_awaiting_or_cancelled(self):
        for status, expected_calls in (
            ("partial", 2),
            ("awaiting_input", 2),
            ("awaiting_user_response", 2),
            ("cancelled", 2),
            ("auth_required", 2),
            ("error", 2),
            ("failed", 2),
            ("success", 1),
            ("completed", 1),
        ):
            calls = []

            def handler(x, _st=status):
                calls.append(x)
                return {"status": _st}

            for resume in (None, f"m-{status}"):
                tool = SimpleNamespace(name="demo", handler=handler)
                agent = SimpleNamespace(registry=SimpleNamespace(list_tools=lambda _t=tool: [_t]))
                install_branch_wrappers(
                    agent,
                    owner_scope="alice",
                    project_scope="test",
                    mission_id=f"m-{status}",
                    mission_fp="fp-1",
                    prompt="x",
                    context_dict={},
                    resume_mid=resume,
                )
                tool.handler(1)
            self.assertEqual(len(calls), expected_calls, f"Failed for status={status}")

    def test_cancelled_mission_cannot_be_resumed(self):
        mark_mission_cancelled("alice", "test", "m-cancelled-1")
        err = check_resume_allowed("alice", "test", "m-cancelled-1", "fp-1")
        self.assertIsNotNone(err)
        self.assertIn("annulée", err)
