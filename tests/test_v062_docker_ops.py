import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.pb_ops_watchdog import backup_sqlite_daily


class TestV062DockerOps(unittest.TestCase):
    def test_watchdog_backup_uses_docker_snapshot_when_container_running(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir = root / "data"
            backups_dir = root / "backups"
            data_dir.mkdir()

            def _fake_snapshot(container: str, docker_bin: str, env: dict, dst_dir: Path) -> int:
                self.assertEqual(container, "ecom-agent")
                conn = sqlite3.connect(str(dst_dir / "ecom_agent.db"))
                conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")
                conn.execute("INSERT INTO t VALUES (1)")
                conn.commit()
                conn.close()
                (dst_dir / "knowledge_base.json").write_text("[]", encoding="utf-8")
                return 2

            with mock.patch(
                "scripts.pb_ops_watchdog._is_docker_container_running",
                return_value=(True, "/usr/local/bin/docker", {}),
            ), mock.patch(
                "scripts.pb_ops_watchdog._snapshot_from_docker_container",
                side_effect=_fake_snapshot,
            ):
                res = backup_sqlite_daily(data_dir, backups_dir, docker_container="ecom-agent")

            self.assertEqual(res["status"], "backed_up")
            self.assertEqual(res["source"], "docker:ecom-agent")
            self.assertEqual(res["files"], 2)
            backed_db = Path(res["dir"]) / "ecom_agent.db"
            self.assertTrue(backed_db.exists())
            conn = sqlite3.connect(str(backed_db))
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM t").fetchone()[0], 1)
            conn.close()

            # 同日二次执行跳过备份时也应保留真实来源标签（不回退为 host）
            res_again = backup_sqlite_daily(data_dir, backups_dir, docker_container="ecom-agent")
            self.assertEqual(res_again["status"], "already_backed_up")
            self.assertEqual(res_again["source"], "docker:ecom-agent")

    def test_docker_files_present_and_sane(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        dockerfile = (repo_root / "Dockerfile").read_text(encoding="utf-8")
        compose = (repo_root / "docker-compose.yml").read_text(encoding="utf-8")
        dockerignore = (repo_root / ".dockerignore").read_text(encoding="utf-8")

        self.assertIn("FROM python:3.12-slim", dockerfile)
        self.assertIn("HEALTHCHECK", dockerfile)
        self.assertIn("uvicorn", dockerfile)
        self.assertIn("ecom_agent_data:/app/data", compose)
        self.assertIn("host.lima.internal:18766/v1", compose)
        self.assertIn(".env", dockerignore)
        self.assertIn("data", dockerignore)


if __name__ == "__main__":
    unittest.main()
