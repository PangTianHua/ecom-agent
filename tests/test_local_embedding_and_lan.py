from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi import HTTPException

import app as app_mod
from src.rag import LocalKnowledgeRAG, OpenAICompatibleEmbeddingProvider


class _DummyResp:
    def __init__(self, payload: dict):
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._payload


class TestLocalEmbeddingAndLanAccess(unittest.TestCase):
    def test_openai_compat_provider_headers_mrl_and_unlimited_quota(self) -> None:
        captured: list[dict] = []

        def fake_post(url: str, headers: dict, json: dict):
            captured.append({"url": url, "headers": headers, "json": json})
            inp = json["input"]
            items = [inp] if isinstance(inp, str) else list(inp)
            data = [
                {"index": i, "embedding": [3.0, 4.0, 0.0, 99.0]}
                for i in range(len(items))
            ]
            return _DummyResp({"data": data})

        mock_client = MagicMock()
        mock_client.__enter__.return_value.post.side_effect = fake_post

        provider = OpenAICompatibleEmbeddingProvider(
            base_url="http://127.0.0.1:18766",
            model="Qwen3-Embedding-0.6B",
            output_dimensionality=2,
        )
        self.assertEqual(provider.model_name, "local:Qwen3-Embedding-0.6B:2")
        self.assertFalse(provider.requires_quota_guard)

        with tempfile.TemporaryDirectory() as tmp:
            kb_path = Path(tmp) / "kb.json"
            rag = LocalKnowledgeRAG(
                kb_path,
                embedding_provider=provider,
                vector_cache_path=Path(tmp) / "vec.db",
                daily_call_limit=1,  # 即便日限设为 1，本地模式也绝不触发云端配额熔断
                rpm_limit=1,
            )
            quota = rag.get_embed_quota_status()
            self.assertTrue(quota["enabled"])
            self.assertTrue(quota["unlimited"])
            self.assertFalse(quota["quota_guarded"])

            with patch("src.rag.httpx.Client", return_value=mock_client):
                res1 = rag.search("开荒保洁多少钱", top_k=2)
                res2 = rag.search("发票怎么开", top_k=2)

            self.assertEqual(res1[0]["retrieval"], "hybrid_rrf")
            self.assertEqual(res2[0]["retrieval"], "hybrid_rrf")

            # 校验文档批量请求带 X-Input-Type: document，查询请求带 X-Input-Type: query
            doc_calls = [c for c in captured if c["headers"].get("X-Input-Type") == "document"]
            q_calls = [c for c in captured if c["headers"].get("X-Input-Type") == "query"]
            self.assertGreaterEqual(len(doc_calls), 1)
            self.assertEqual(len(q_calls), 2)
            self.assertTrue(doc_calls[0]["url"].endswith("/v1/embeddings"))

    def test_allow_lan_admin_still_blocks_public_tunnel_proxy(self) -> None:
        def make_req(host: str, headers: dict[str, str] | None = None):
            req = MagicMock()
            req.client = MagicMock()
            req.client.host = host
            req.headers = headers or {}
            req.query_params = {}
            return req

        # 默认 allow_lan_admin=False：局域网 IP 被拒
        with patch.object(app_mod, "settings", MagicMock(allow_lan_admin=False, admin_access_token="")):
            with self.assertRaises(HTTPException) as ctx:
                app_mod.require_admin_access(make_req("192.168.1.50"))
            self.assertEqual(ctx.exception.status_code, 403)

        # allow_lan_admin=True：直连私网 IP 放行
        with patch.object(app_mod, "settings", MagicMock(allow_lan_admin=True, admin_access_token="")):
            app_mod.require_admin_access(make_req("192.168.1.50"))

            # 但只要带反向代理/公网隧道头（如 cpolar 注入的 X-Forwarded-For），一律 403 拦截！
            with self.assertRaises(HTTPException) as ctx:
                app_mod.require_admin_access(
                    make_req("127.0.0.1", {"x-forwarded-for": "1.2.3.4"})
                )
            self.assertEqual(ctx.exception.status_code, 403)

            with self.assertRaises(HTTPException) as ctx:
                app_mod.require_admin_access(
                    make_req("192.168.1.50", {"x-forwarded-host": "demo.cpolar.top"})
                )
            self.assertEqual(ctx.exception.status_code, 403)


if __name__ == "__main__":
    unittest.main()
