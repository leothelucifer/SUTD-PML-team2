#!/usr/bin/env python3
"""Read-only health check of an MLflow server after a pipeline run: is everything the project logs there, and is it in good shape?

    export SEPSIS_MLFLOW_HOSTS=<the server's address>          # only for a server on a public address
    python scripts/mlflow_check.py --uri http://<address>:5000

It reads experiments, runs, artifacts, the model registry and traces, and changes nothing. Each line is PASS, WARN or FAIL
with the area and what was found; the exit code is 1 when anything FAILs. WARN means "not there yet or not expected on every
setup" (for example the evaluation runs exist only after an approval), FAIL means something that should hold does not (a run
stuck or failed, a stay-level file in MLflow, a test metric in a selection run).

Needs the ``tracking`` extra (``pip install -e ".[tracking]"``), and the server reachable from where you run it (your address
open on its security group). Paste the output back if you want it interpreted.
"""

import argparse
import datetime
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

TUNING, SELECTION, RESOURCES = "sepsis-warning-tuning", "sepsis-warning-selection", "sepsis-warning-resources"
EVALUATION, TRACES = "sepsis-warning-evaluation", "my-experiment"
MODEL = "sepsis-warning"
STUCK_AFTER_MINUTES = 240        # a run still RUNNING this long after it started is not a live step any more
FORBIDDEN_METRIC_WORDS = ("internal_test", "external_test")


class Report:
    def __init__(self, out=print):
        self.items: list[tuple[str, str, str]] = []
        self.out = out

    def add(self, level: str, area: str, detail: str) -> None:
        self.items.append((level, area, detail))
        self.out(f"{level:4s}  {area:34s} {detail}")

    def count(self, level: str) -> int:
        return sum(1 for item in self.items if item[0] == level)


def newest(client, experiment_id: str, filter_string: str):
    found = client.search_runs([experiment_id], filter_string=filter_string, order_by=["attributes.start_time DESC"], max_results=1)
    return found[0] if found else None


def minutes_since(millis: int) -> float:
    return (datetime.datetime.now(datetime.UTC).timestamp() * 1000 - millis) / 60000


def artifact_names(client, run_id: str, path: str | None = None, depth: int = 3) -> set[str]:
    """Every artifact path under a run (limited depth), so a forbidden file name can be found anywhere."""
    names: set[str] = set()
    for item in client.list_artifacts(run_id, path):
        names.add(item.path)
        if item.is_dir and depth > 0:
            names |= artifact_names(client, run_id, item.path, depth - 1)
    return names


def check_tuning(client, experiments: dict, report: Report) -> None:
    experiment = experiments.get(TUNING)
    run = newest(client, experiment.experiment_id, "tags.run_kind = 'tuning'") if experiment else None
    if run is None:
        report.add("WARN", "tuning run", "none yet (run workflow 3 train; the Tune step logs it)")
        return
    tags, params = run.data.tags, run.data.params
    status = run.info.status
    if status == "FAILED":
        report.add("FAIL", "tuning run", f"FAILED: {tags.get('error', 'no error tag')}")
    elif status == "RUNNING" and minutes_since(run.info.start_time) > STUCK_AFTER_MINUTES:
        report.add("FAIL", "tuning run", f"still RUNNING {minutes_since(run.info.start_time) / 60:.1f} h after it started: the step was lost")
    else:
        report.add("PASS", "tuning run", f"{status}; search={params.get('search', 'random (older run)')}")
    children = client.search_runs([experiment.experiment_id], filter_string=f"tags.mlflow.parentRunId = '{run.info.run_id}'", max_results=500)
    if not children:
        report.add("FAIL", "tuning trials", "the parent run has no child runs")
    else:
        models: dict[str, int] = {}
        for child in children:
            if child.data.tags.get("best") == "true":
                models[child.data.tags.get("model", "?")] = models.get(child.data.tags.get("model", "?"), 0) + 1
        all_models = {c.data.tags.get("model", "?") for c in children}
        pruned = sum(c.data.tags.get("pruned") == "true" for c in children)
        if status == "FINISHED" and sorted(all_models) != sorted(m for m, n in models.items() if n == 1):
            report.add("FAIL", "tuning winners", f"each model needs exactly one best trial, found {models or 'none'}")
        else:
            report.add("PASS", "tuning trials", f"{len(children)} child runs for {len(all_models)} models, {pruned} pruned, winners tagged")
    if tags.get("logged") != "live":
        report.add("WARN", "live logging", "this tuning run was logged after the fact (an older image), not while it ran")
    if status == "FINISHED":
        names = artifact_names(client, run.info.run_id)
        report.add("PASS" if "tables/tuning_results.json" in names else "WARN", "tuning table",
                   "tables/tuning_results.json present" if "tables/tuning_results.json" in names else "tables/tuning_results.json missing")
        peaks = [k for k in run.data.metrics if k.startswith("peak.")]
        report.add("PASS" if peaks else "WARN", "tuning resources", f"{len(peaks)} peak metrics" if peaks else "no peak metrics (older image?)")
    bad = [k for k in run.data.metrics if any(w in k for w in FORBIDDEN_METRIC_WORDS)]
    if bad:
        report.add("FAIL", "tuning guardrail", f"test-split metrics in a tuning run: {bad[:3]}")


def check_resources(client, experiments: dict, report: Report) -> None:
    experiment = experiments.get(RESOURCES)
    run = newest(client, experiment.experiment_id, "tags.step = 'train'") if experiment else None
    if run is None:
        report.add("WARN", "resources run", "none yet (needs the image with system metrics, then a train run)")
        return
    status = run.info.status
    report.add("PASS" if status == "FINISHED" else "FAIL", "resources run", f"{status}, pipeline run {run.data.tags.get('pipeline_run', 'n/a')}")
    metrics = run.data.metrics
    for key in ("peak.process_rss_mb", "peak.cpu_percent", "peak.system_memory_mb"):
        report.add("PASS" if key in metrics else "WARN", f"resources {key}", f"{metrics[key]:.1f}" if key in metrics else "missing")
    limit, peak = metrics.get("container.memory_limit_mb"), metrics.get("peak.container_memory_mb")
    if limit and peak:
        report.add("PASS" if peak < 0.9 * limit else "WARN", "memory headroom", f"peak {peak:.0f} MB of {limit:.0f} MB ({100 * peak / limit:.0f}%)")
    else:
        report.add("WARN", "memory headroom", "the container's memory limit or peak is not exposed here (CPU and process figures still are)")
    series = client.get_metric_history(run.info.run_id, "system/cpu_utilization_percentage")
    report.add("PASS" if series else "WARN", "system metrics series", f"{len(series)} CPU samples" if series else "no sampled series (psutil missing?)")


def check_selection(client, experiments: dict, report: Report) -> None:
    experiment = experiments.get(SELECTION)
    run = newest(client, experiment.experiment_id, "tags.run_kind = 'selection'") if experiment else None
    if run is None:
        report.add("WARN", "selection run", "none yet")
        return
    report.add("PASS" if run.info.status == "FINISHED" else "FAIL", "selection run",
               f"{run.info.status}; selected {run.data.tags.get('selected_model', '?')}")
    children = client.search_runs([experiment.experiment_id], filter_string=f"tags.mlflow.parentRunId = '{run.info.run_id}'", max_results=100)
    selected = [c for c in children if c.data.tags.get("selected") == "true"]
    report.add("PASS" if children and len(selected) == 1 else "FAIL", "selection candidates",
               f"{len(children)} candidate runs, {len(selected)} selected")
    names = artifact_names(client, run.info.run_id)
    report.add("PASS" if "tables/validation_models.json" in names else "WARN", "selection table",
               "tables/validation_models.json present" if "tables/validation_models.json" in names else "tables/validation_models.json missing")
    report.add("PASS" if any(n.startswith("model-report/") for n in names) else "WARN", "model-report files",
               "attached" if any(n.startswith("model-report/") for n in names) else "not attached to the selection run")
    bad = [k for k in [*run.data.metrics, *(m for c in children for m in c.data.metrics)] if any(w in k for w in FORBIDDEN_METRIC_WORDS)]
    if bad:
        report.add("FAIL", "selection guardrail", f"test-split metrics in a selection run: {bad[:3]}")
    else:
        report.add("PASS", "selection guardrail", "no test-split metrics in the selection run or its candidates")


def check_privacy(client, experiments: dict, report: Report) -> None:
    from sepsis_warning.lifecycle.tracking import NEVER_LOGGED

    found: list[str] = []
    for experiment in experiments.values():
        for run in client.search_runs([experiment.experiment_id], order_by=["attributes.start_time DESC"], max_results=20):
            for name in artifact_names(client, run.info.run_id):
                if Path(name).name in NEVER_LOGGED:
                    found.append(f"{experiment.name}/{name}")
    report.add("FAIL" if found else "PASS", "no stay-level files", f"found {found[:3]}" if found else "none of the recent runs holds a stay-level or model file")


def check_registry(client, report: Report) -> None:
    versions = client.search_model_versions(f"name = '{MODEL}'")
    if not versions:
        report.add("WARN", "model registry", f"no versions of {MODEL} yet")
        return
    latest = max(versions, key=lambda v: int(v.version))
    report.add("PASS", "model registry", f"{len(versions)} versions; newest v{latest.version}")
    tags = latest.tags
    report.add("PASS" if tags.get("bundle_sha256") else "FAIL", "version hash", "bundle_sha256 recorded" if tags.get("bundle_sha256") else "bundle_sha256 tag missing")
    model = client.get_registered_model(MODEL)
    report.add("PASS" if model.description else "WARN", "model description", "set" if model.description else "empty")
    for alias in ("candidate", "production"):
        try:
            report.add("PASS", f"alias @{alias}", f"-> v{client.get_model_version_by_alias(MODEL, alias).version}")
        except Exception:  # noqa: BLE001 - a missing alias raises
            report.add("WARN", f"alias @{alias}", "not set" + (" (set by a release)" if alias == "production" else ""))
    try:
        import mlflow

        info = mlflow.models.get_model_info(f"models:/{MODEL}/{latest.version}")
        report.add("PASS" if info.signature else "WARN", "model signature", "present" if info.signature else "missing")
    except Exception as error:  # noqa: BLE001 - the artifact store may be out of reach from here
        report.add("WARN", "model signature", f"could not read it: {type(error).__name__}")


def check_evaluation(client, experiments: dict, report: Report) -> None:
    experiment = experiments.get(EVALUATION)
    run = newest(client, experiment.experiment_id, "") if experiment else None
    if run is None:
        report.add("WARN", "frozen evaluation", "none yet (it runs after an approval)")
        return
    keys = list(run.data.metrics)
    ok = any(k.startswith("internal_test.") for k in keys) and any(k.startswith("external_test.") for k in keys)
    report.add("PASS" if ok and run.info.status == "FINISHED" else "FAIL", "frozen evaluation",
               f"{run.info.status}; version {run.data.tags.get('model_version', '?')}; both test splits {'scored' if ok else 'NOT both scored'}")
    hourly = [k for k in keys if k.startswith("internal_test.hourly_")]
    report.add("PASS" if hourly else "WARN", "hourly classification metrics", f"{len(hourly)} under internal_test" if hourly else "missing")


def check_traces(client, experiments: dict, report: Report) -> None:
    experiment = experiments.get(TRACES)
    if experiment is None:
        report.add("WARN", "step traces", f"no {TRACES} experiment yet (needs the tracing image, then a run)")
        return
    try:
        traces = client.search_traces(experiment_ids=[experiment.experiment_id], max_results=50)
    except Exception as error:  # noqa: BLE001
        report.add("WARN", "step traces", f"could not read traces: {type(error).__name__}")
        return
    steps = sorted({s.name for t in traces for s in t.data.spans if s.name.startswith("pipeline-step")})
    report.add("PASS" if steps else "WARN", "step traces", f"{len(traces)} traces; steps {', '.join(steps)}" if steps else f"{len(traces)} traces, none from a pipeline step")


def run_checks(uri: str, out=print) -> Report:
    from mlflow.tracking import MlflowClient

    from sepsis_warning.lifecycle.tracking import check_tracking_uri

    report = Report(out)
    try:
        check_tracking_uri(uri)
    except ValueError as error:
        report.add("FAIL", "tracking address", f"{error} (set SEPSIS_MLFLOW_HOSTS to the server's host)")
        return report
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    try:
        experiments = {e.name: e for e in client.search_experiments()}
    except Exception as error:  # noqa: BLE001
        report.add("FAIL", "server", f"cannot read {uri}: {type(error).__name__}: {str(error)[:120]}")
        return report
    report.add("PASS", "server", f"{len(experiments)} experiments")
    for name in (TUNING, SELECTION, RESOURCES):
        report.add("PASS" if name in experiments else "WARN", f"experiment {name}", "present" if name in experiments else "not created yet")
    for step in (check_tuning, check_resources, check_selection, check_evaluation, check_traces):
        try:
            step(client, experiments, report)
        except Exception as error:  # noqa: BLE001 - one broken check must not hide the others
            report.add("WARN", step.__name__, f"could not run: {type(error).__name__}: {str(error)[:120]}")
    for step in (check_privacy,):
        try:
            step(client, experiments, report)
        except Exception as error:  # noqa: BLE001
            report.add("WARN", step.__name__, f"could not run: {type(error).__name__}: {str(error)[:120]}")
    try:
        check_registry(client, report)
    except Exception as error:  # noqa: BLE001
        report.add("WARN", "check_registry", f"could not run: {type(error).__name__}: {str(error)[:120]}")
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--uri", default=os.environ.get("MLFLOW_TRACKING_URI"), help="MLflow server, e.g. http://1.2.3.4:5000")
    args = parser.parse_args(argv)
    if not args.uri:
        print("give --uri or set MLFLOW_TRACKING_URI", file=sys.stderr)
        return 2
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    report = run_checks(args.uri)
    print(f"\n{report.count('PASS')} passed, {report.count('WARN')} warnings, {report.count('FAIL')} failed")
    return 1 if report.count("FAIL") else 0


if __name__ == "__main__":
    sys.exit(main())
