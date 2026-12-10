import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import delivery


class DeliveryTests(unittest.TestCase):
    def test_missing_live_evidence_blocks_packaging(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            results = root / "results"
            results.mkdir()
            with patch.object(delivery, "ROOT", root), patch.object(delivery, "RESULTS", results):
                self.assertTrue(delivery.verify_live())
                with self.assertRaises(RuntimeError):
                    delivery.package()
                self.assertFalse((root / "dist/halden-credit-tier-a.zip").exists())

    def test_artifact_relocation_preserves_runs_and_requires_real_files(self):
        with tempfile.TemporaryDirectory() as folder:
            package = Path(folder)
            relative = Path("mlruns/1/run-123/artifacts")
            (package / relative).mkdir(parents=True)
            (package / relative / "metrics.json").write_text('{"accuracy": 0.5}')
            with sqlite3.connect(package / "mlflow.db") as con:
                con.execute("CREATE TABLE experiments (artifact_location TEXT)")
                con.execute("CREATE TABLE runs (run_uuid TEXT,artifact_uri TEXT)")
                con.execute("INSERT INTO experiments VALUES (?)", (str(delivery.ROOT / "mlruns/0"),))
                con.execute("INSERT INTO runs VALUES (?,?)", ("run-123", str(delivery.ROOT / relative)))
            delivery.relocate_tracking(package)
            with sqlite3.connect(package / "mlflow.db") as con:
                run = con.execute("SELECT * FROM runs").fetchone()
                self.assertEqual(run, ("run-123", str(relative)))
                self.assertEqual((package / run[1] / "metrics.json").read_text(), '{"accuracy": 0.5}')

    def test_missing_artifact_cannot_be_relabelled_as_portable(self):
        with tempfile.TemporaryDirectory() as folder:
            package = Path(folder)
            with sqlite3.connect(package / "mlflow.db") as con:
                con.execute("CREATE TABLE experiments (artifact_location TEXT)")
                con.execute("CREATE TABLE runs (artifact_uri TEXT)")
                con.execute("INSERT INTO runs VALUES (?)", (str(delivery.ROOT / "mlruns/1/missing/artifacts"),))
            with self.assertRaises(RuntimeError):
                delivery.relocate_tracking(package)


if __name__ == "__main__":
    unittest.main()
