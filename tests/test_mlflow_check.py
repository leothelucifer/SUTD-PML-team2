"""scripts/mlflow_check.py reads a real MLflow store and says PASS, WARN or FAIL for what the pipeline should have logged."""

import importlib.util
import os
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("mlflow_check", ROOT / "scripts" / "mlflow_check.py")
mc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mc)

HAVE_MLFLOW = importlib.util.find_spec("mlflow") is not None


def lines(report):
    return {area: (level, detail) for level, area, detail in report.items}


@unittest.skipUnless(HAVE_MLFLOW, "needs the tracking extra")
class CheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from sepsis_warning.cli import run_experiment
        from sepsis_warning.data import generate_synthetic, load_patients
        from sepsis_warning.data.splits import split_patients
        from sepsis_warning.lifecycle.tracking import TuningRunLog
        from sepsis_warning.training import tuning

        cls.temp = tempfile.TemporaryDirectory()
        root = Path(cls.temp.name)
        data = root / "data"
        generate_synthetic(data, source_size=120, external_size=20)
        (data / "SYNTHETIC.json").write_text("{}")
        cls.store = f"sqlite:///{root / 'store' / 'mlflow.db'}"
        log = TuningRunLog(cls.store, system_metrics=False)
        results, summary, tuned = tuning.run_search(
            split_patients(load_patients(data), 42)["train"], folds=2, trials=1, seed=5, max_stays=60, only=["logistic_regression"],
            on_start=log.start, on_trial=log.trial, on_model=log.model_done, progress=lambda _: None)
        tuning.write_outputs(root / "tune", results, summary, tuned, models_config_sha256="a" * 64, space_sha256="b" * 64,
                             data_note="synthetic_fixture")
        log.finish(root / "tune")
        run_experiment(Namespace(data=data, splits=None, output=root / "run", seed=42, window=6, budget=0.2, cooldown=6,
                                 splits_summary=None, dvc_lock=None, mlflow_uri=cls.store, register_model=True))
        cls.report = mc.run_checks(cls.store, out=lambda *_: None)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_a_healthy_store_has_no_failures_and_says_what_is_still_to_come(self):
        found = lines(self.report)
        self.assertEqual(self.report.count("FAIL"), 0, [i for i in self.report.items if i[0] == "FAIL"])
        for area in ("tuning run", "tuning trials", "tuning table", "selection run", "selection candidates", "selection guardrail",
                     "resources run", "no stay-level files", "model registry", "version hash"):
            self.assertEqual(found[area][0], "PASS", (area, found[area]))
        self.assertEqual(found["frozen evaluation"][0], "WARN")        # no approval yet
        self.assertEqual(found["step traces"][0], "WARN")              # no traced step in this store

    def test_a_failed_tuning_run_and_a_stuck_one_are_failures(self):
        import mlflow

        with tempfile.TemporaryDirectory() as temp:
            store = f"sqlite:///{temp}/mlflow.db"
            mlflow.set_tracking_uri(store)
            mlflow.set_experiment(mc.TUNING)
            with self.assertRaises(RuntimeError):
                with mlflow.start_run():
                    mlflow.set_tags({"run_kind": "tuning", "error": "ValueError: boom"})
                    raise RuntimeError("the step died")
            self.assertEqual(lines(mc.run_checks(store, out=lambda *_: None))["tuning run"][0], "FAIL")

    def test_a_stay_level_file_or_a_test_metric_in_mlflow_is_a_failure(self):
        import mlflow

        with tempfile.TemporaryDirectory() as temp:
            store = f"sqlite:///{temp}/mlflow.db"
            mlflow.set_tracking_uri(store)
            mlflow.set_experiment(mc.SELECTION)
            with mlflow.start_run():
                mlflow.set_tag("run_kind", "selection")
                mlflow.log_metric("internal_test.auroc", 0.9)
                (Path(temp) / "validation_scores.csv").write_text("a\n1\n")
                mlflow.log_artifact(str(Path(temp) / "validation_scores.csv"))
            found = lines(mc.run_checks(store, out=lambda *_: None))
            self.assertEqual(found["no stay-level files"][0], "FAIL")
            self.assertEqual(found["selection guardrail"][0], "FAIL")

    def test_an_empty_store_only_warns_and_a_refused_address_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            report = mc.run_checks(f"sqlite:///{temp}/mlflow.db", out=lambda *_: None)
            self.assertEqual(report.count("FAIL"), 0)
            self.assertGreater(report.count("WARN"), 3)
        refused = mc.run_checks("http://example.com:5000", out=lambda *_: None)
        self.assertEqual([i[:2] for i in refused.items], [("FAIL", "tracking address")])

    def test_the_exit_code_follows_the_failures(self):
        self.assertEqual(mc.main(["--uri", "http://example.com:5000"]), 1)
        with tempfile.TemporaryDirectory() as temp:
            self.assertEqual(mc.main(["--uri", f"sqlite:///{temp}/mlflow.db"]), 0)


if __name__ == "__main__":
    unittest.main()
