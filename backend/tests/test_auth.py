import asyncio
import unittest

from fastapi import HTTPException

from backend.core.auth import AuthSettings, require_role


class AuthTests(unittest.TestCase):
    def test_auth_disabled_allows(self):
        dep = require_role(AuthSettings(admin_api_key="", analyst_api_key=""), {"admin"})
        out = asyncio.run(dep(None))
        self.assertEqual(out.get("auth"), "disabled")

    def test_auth_rejects_missing_key_when_enabled(self):
        dep = require_role(AuthSettings(admin_api_key="adminkey", analyst_api_key=""), {"admin"})
        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(dep(None))
        self.assertEqual(ctx.exception.status_code, 401)

    def test_auth_accepts_admin_key(self):
        dep = require_role(AuthSettings(admin_api_key="adminkey", analyst_api_key=""), {"admin"})
        out = asyncio.run(dep("adminkey"))
        self.assertEqual(out.get("role"), "admin")

    def test_auth_forbids_role_mismatch(self):
        dep = require_role(AuthSettings(admin_api_key="adminkey", analyst_api_key="analystkey"), {"admin"})
        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(dep("analystkey"))
        self.assertEqual(ctx.exception.status_code, 403)


if __name__ == "__main__":
    unittest.main()
