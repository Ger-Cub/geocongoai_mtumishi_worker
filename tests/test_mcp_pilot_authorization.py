import os
import unittest
from unittest.mock import patch

from fastapi import HTTPException

from worker.mcp_pilot_authorization import require_pilot_user


ALICE = "c1c5188a-d3eb-43f3-a085-bdba8e292830"
BOB = "dc9d1333-548d-4c48-bf85-99e54f60c8a9"


class PilotAuthorizationTests(unittest.TestCase):
    def assert_rejected(self, identity, status):
        with self.assertRaises(HTTPException) as error:
            require_pilot_user(identity)
        self.assertEqual(error.exception.status_code, status)
        if str(identity):
            self.assertNotIn(str(identity), error.exception.detail)

    def test_disabled_by_default_and_only_literal_one_enables(self):
        for flag in (None, "", "0", "true", " 1", "1 ", "2"):
            env = {"MCP_PILOT_ALLOWED_USER_IDS": ALICE}
            if flag is not None:
                env["MCP_PILOT_ENABLED"] = flag
            with self.subTest(flag=flag), patch.dict(os.environ, env, clear=True):
                self.assert_rejected(ALICE, 503)

    def test_allowlist_is_case_insensitive_and_whitespace_is_trimmed(self):
        with patch.dict(os.environ, {"MCP_PILOT_ENABLED": "1",
                                     "MCP_PILOT_ALLOWED_USER_IDS": f" {ALICE.upper()} , {BOB} "}, clear=True):
            self.assertIsNone(require_pilot_user(ALICE))
            self.assertIsNone(require_pilot_user(BOB.upper()))
            self.assert_rejected("00000000-0000-0000-0000-000000000001", 403)

    def test_any_bad_configuration_fails_closed_even_for_valid_entry(self):
        for value in (None, "", " ", ",", ALICE + ",", "," + ALICE,
                      ALICE + ",not-a-uuid", "{" + ALICE + "}", ALICE.replace("-", "")):
            env = {"MCP_PILOT_ENABLED": "1"}
            if value is not None:
                env["MCP_PILOT_ALLOWED_USER_IDS"] = value
            with self.subTest(value=value), patch.dict(os.environ, env, clear=True):
                self.assert_rejected(ALICE, 503)

    def test_bad_or_untrusted_identity_is_never_allowed(self):
        with patch.dict(os.environ, {"MCP_PILOT_ENABLED": "1", "MCP_PILOT_ALLOWED_USER_IDS": ALICE}, clear=True):
            for identity in (None, "", " " + ALICE, ALICE + " ", "{" + ALICE + "}",
                             ALICE.replace("-", ""), 42, [ALICE], BOB):
                with self.subTest(identity=identity):
                    self.assert_rejected(identity, 403)

    def test_policy_is_rechecked_when_configuration_changes(self):
        with patch.dict(os.environ, {"MCP_PILOT_ENABLED": "1", "MCP_PILOT_ALLOWED_USER_IDS": ALICE}, clear=True):
            require_pilot_user(ALICE)
            os.environ["MCP_PILOT_ALLOWED_USER_IDS"] = BOB
            self.assert_rejected(ALICE, 403)
            require_pilot_user(BOB)
            os.environ["MCP_PILOT_ENABLED"] = "0"
            self.assert_rejected(BOB, 503)


if __name__ == "__main__":
    unittest.main()