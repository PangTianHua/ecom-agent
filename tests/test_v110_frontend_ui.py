from __future__ import annotations

import dataclasses
import re
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

import app as app_mod

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "src" / "static"


class TestV110FrontendUI(unittest.TestCase):
    def test_root_and_static_assets_serving_and_security(self) -> None:
        with TestClient(app_mod.app) as client:
            # 1. Root HTML
            r_home = client.get("/")
            self.assertEqual(r_home.status_code, 200)
            self.assertIn("text/html", r_home.headers.get("content-type", ""))
            self.assertEqual(r_home.headers.get("cache-control"), "no-cache")
            self.assertIn('<meta name="color-scheme" content="light dark"', r_home.text)
            self.assertIn("/static/css/tokens.css", r_home.text)
            self.assertIn("/static/js/app.js", r_home.text)

            # 2. CSS & JS assets
            r_css = client.get("/static/css/tokens.css")
            self.assertEqual(r_css.status_code, 200)
            self.assertIn("text/css", r_css.headers.get("content-type", ""))
            self.assertEqual(r_css.headers.get("cache-control"), "no-cache")

            r_js = client.get("/static/js/app.js")
            self.assertEqual(r_js.status_code, 200)
            self.assertIn("javascript", r_js.headers.get("content-type", ""))
            self.assertEqual(r_js.headers.get("cache-control"), "no-cache")

            # 3. Path traversal protection
            self.assertEqual(client.get("/static/../config.py").status_code, 404)
            self.assertEqual(client.get("/static/../../app.py").status_code, 404)

            # 4. Public tunnel isolation (403 when X-Forwarded-For present and no token)
            self.assertEqual(
                client.get("/", headers={"X-Forwarded-For": "8.8.8.8"}).status_code,
                403,
            )
            self.assertEqual(
                client.get("/static/js/app.js", headers={"X-Forwarded-For": "8.8.8.8"}).status_code,
                403,
            )

            # 5. Health version
            r_health = client.get("/health")
            self.assertEqual(r_health.status_code, 200)
            self.assertTrue(str(r_health.json()["version"]).startswith("1."))

    def test_remote_token_sets_httponly_cookie_for_static_assets(self) -> None:
        patched_settings = dataclasses.replace(app_mod.settings, admin_access_token="secret_token_v110")
        with mock.patch.object(app_mod, "settings", patched_settings):
            with TestClient(app_mod.app) as client:
                # Without token over forwarded header -> 401
                self.assertEqual(
                    client.get("/static/js/app.js", headers={"X-Forwarded-For": "1.2.3.4"}).status_code,
                    401,
                )
                # Visiting /?token=... issues HttpOnly cookie
                r_home = client.get(
                    "/?token=secret_token_v110",
                    headers={"X-Forwarded-For": "1.2.3.4"},
                )
                self.assertEqual(r_home.status_code, 200)
                self.assertIn("ecom_admin_token", r_home.cookies)

                # Subsequent static asset request with cookie succeeds over forwarded header
                r_asset = client.get(
                    "/static/js/app.js",
                    headers={"X-Forwarded-For": "1.2.3.4"},
                )
                self.assertEqual(r_asset.status_code, 200)

    def test_frontend_js_has_no_native_blocking_popups(self) -> None:
        js_files = list((STATIC_DIR / "js").rglob("*.js"))
        self.assertGreaterEqual(len(js_files), 8)
        banned_re = re.compile(r"\b(?:window\.)?(?:prompt|confirm|alert)\s*\(")
        for js_file in js_files:
            text = js_file.read_text(encoding="utf-8")
            self.assertIsNone(
                banned_re.search(text),
                f"Found native blocking popup in {js_file.name}",
            )


if __name__ == "__main__":
    unittest.main()
