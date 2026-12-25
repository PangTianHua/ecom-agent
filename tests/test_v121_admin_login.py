from __future__ import annotations

import dataclasses
import unittest
from unittest import mock

from fastapi.testclient import TestClient

import app as app_mod


class TestV121AdminLogin(unittest.TestCase):
    def setUp(self) -> None:
        app_mod._AUTH_FAIL_BUCKETS.clear()
        app_mod._AUTH_LOCKED_UNTIL.clear()

    def tearDown(self) -> None:
        app_mod._AUTH_FAIL_BUCKETS.clear()
        app_mod._AUTH_LOCKED_UNTIL.clear()

    def test_public_login_page_cookie_and_logout(self) -> None:
        patched = dataclasses.replace(app_mod.settings, admin_access_token="1224")
        with mock.patch.object(app_mod, "settings", patched):
            with TestClient(app_mod.app, base_url="https://ecom.cckaihuang.site") as client:
                hdrs = {"X-Forwarded-For": "203.0.113.10", "X-Forwarded-Proto": "https"}

                # 未登录访问 / 返回 401 且渲染登录表单
                r_home = client.get("/", headers=hdrs)
                self.assertEqual(r_home.status_code, 401)
                self.assertIn("/api/auth/login", r_home.text)
                self.assertIn("微信小店 AI 工作台", r_home.text)

                # 正确口令登录 -> 200 + 30天 HttpOnly Cookie
                r_login = client.post("/api/auth/login", json={"password": "1224"}, headers=hdrs)
                self.assertEqual(r_login.status_code, 200)
                set_cookie = r_login.headers.get("set-cookie", "")
                self.assertIn("ecom_admin_token=1224", set_cookie)
                self.assertIn("HttpOnly", set_cookie)
                self.assertIn("Max-Age=2592000", set_cookie)
                self.assertIn("Secure", set_cookie)

                # 登录后访问 /、静态资源与 /health 均 200
                self.assertEqual(client.get("/", headers=hdrs).status_code, 200)
                self.assertEqual(client.get("/static/js/app.js", headers=hdrs).status_code, 200)
                self.assertEqual(client.get("/health", headers=hdrs).status_code, 200)

                # 登出后 Cookie 被清除 -> /health 回到 401
                r_out = client.post("/api/auth/logout", headers=hdrs)
                self.assertEqual(r_out.status_code, 200)
                self.assertEqual(client.get("/health", headers=hdrs).status_code, 401)

    def test_bruteforce_lockout_after_five_failures(self) -> None:
        patched = dataclasses.replace(app_mod.settings, admin_access_token="1224")
        with mock.patch.object(app_mod, "settings", patched):
            with TestClient(app_mod.app, base_url="https://ecom.cckaihuang.site") as client:
                hdrs = {"CF-Connecting-IP": "198.51.100.77", "X-Forwarded-For": "198.51.100.77"}
                for i in range(4):
                    r = client.post("/api/auth/login", json={"password": "wrong"}, headers=hdrs)
                    self.assertEqual(r.status_code, 401)
                    self.assertIn(f"还可重试 {4 - i} 次", r.json()["detail"])

                # 第 5 次错误触发 429 锁定
                r5 = client.post("/api/auth/login", json={"password": "wrong"}, headers=hdrs)
                self.assertEqual(r5.status_code, 429)

                # 锁定期间即使输入正确密码也应被拒绝
                r_ok_locked = client.post("/api/auth/login", json={"password": "1224"}, headers=hdrs)
                self.assertEqual(r_ok_locked.status_code, 429)


if __name__ == "__main__":
    unittest.main()
