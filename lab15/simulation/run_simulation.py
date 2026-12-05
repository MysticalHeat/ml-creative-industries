#!/usr/bin/env python3
"""Run isolated synthetic CLI scenarios and write a sanitized JSON receipt."""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path


CASE_ID = "case-01"


def main():
    parser = argparse.ArgumentParser(description="Offline synthetic CLI receipt; no user study.")
    parser.add_argument("--demo-dir", required=True, help="Directory containing original demo.py")
    parser.add_argument("--output", required=True, help="Explicit JSON receipt path")
    args = parser.parse_args()
    demo_dir = Path(args.demo_dir).resolve()
    demo = demo_dir / "demo.py"
    output = Path(args.output).resolve()
    if not demo.is_file():
        parser.error("--demo-dir must contain demo.py")
    if output == demo or demo_dir in output.parents:
        parser.error("output must not be placed inside the demo directory")

    specs = [
        ("S1", ["new", CASE_ID, "--evidence", "enough"], 0),
        ("S1", ["act", CASE_ID, "confirm", "--reason", "synthetic confirm"], 0),
        ("S1", ["show", CASE_ID], 0),
        ("S2", ["new", CASE_ID, "--evidence", "enough"], 0),
        ("S2", ["act", CASE_ID, "correct", "--reason", "synthetic correction", "--class", "1"], 0),
        ("S2", ["show", CASE_ID], 0),
        ("S3", ["new", CASE_ID, "--evidence", "insufficient"], 0),
        ("S3", ["act", CASE_ID, "confirm", "--reason", "synthetic attempt"], 2),
        ("S3", ["act", CASE_ID, "review", "--reason", "synthetic review", "--recipient", "conditional reviewer", "--next-step", "review synthetic case"], 0),
        ("S3", ["show", CASE_ID], 0),
        ("S4", ["new", CASE_ID, "--evidence", "enough", "--simulate-model-error"], 0),
        ("S4", ["act", CASE_ID, "confirm", "--reason", "synthetic attempt"], 2),
        ("S4", ["act", CASE_ID, "correct", "--reason", "synthetic attempt", "--class", "1"], 2),
        ("S4", ["act", CASE_ID, "review", "--reason", "synthetic review", "--recipient", "conditional reviewer", "--next-step", "review synthetic case"], 0),
        ("S4", ["show", CASE_ID], 0),
    ]
    expected_outputs = {
        ("S1", 0): lambda result: result.get("version") == "A13-alpha-2.0"
        and result.get("route") == "expert_action"
        and result.get("model", {}).get("prediction", {}).get("class") == 0,
        ("S1", 1): lambda result: result.get("actions", [{}])[-1].get("action") == "confirm"
        and result.get("actions", [{}])[-1].get("model_updated") is False,
        ("S1", 2): lambda result: result.get("actions", [{}])[-1].get("action") == "confirm",
        ("S2", 0): lambda result: result.get("version") == "A13-alpha-2.0"
        and result.get("model", {}).get("prediction", {}).get("class") == 0,
        ("S2", 1): lambda result: result.get("actions", [{}])[-1].get("action") == "correct"
        and result.get("actions", [{}])[-1].get("result_class") == 1
        and result.get("actions", [{}])[-1].get("model_updated") is False,
        ("S2", 2): lambda result: result.get("actions", [{}])[-1].get("result_class") == 1,
        ("S3", 0): lambda result: result.get("route") == "manual_review",
        ("S3", 2): lambda result: result.get("actions", [{}])[-1].get("status") == "pending_review",
        ("S3", 3): lambda result: result.get("actions", [{}])[-1].get("status") == "pending_review",
        ("S4", 0): lambda result: result.get("model", {}).get("status") == "error"
        and result.get("model", {}).get("error", {}).get("code") == "model_unavailable"
        and result.get("route") == "manual_review",
        ("S4", 3): lambda result: result.get("actions", [{}])[-1].get("status") == "pending_review",
        ("S4", 4): lambda result: result.get("actions", [{}])[-1].get("status") == "pending_review",
    }
    expected_errors = {
        ("S3", 1): "доступна только ручная проверка",
        ("S4", 1): "доступна только ручная проверка",
        ("S4", 2): "доступна только ручная проверка",
    }
    receipt = {
        "kind": "offline synthetic CLI technical receipt; not user research",
        "demo": "A13-alpha-2.0/demo.py",
        "scenarios": {},
    }
    with tempfile.TemporaryDirectory(prefix="lab15-simulation-") as temp:
        root = Path(temp)
        for scenario, args_for_cli, expected in specs:
            scenario_dir = root / scenario
            scenario_dir.mkdir(exist_ok=True)
            db = scenario_dir / "history.sqlite3"
            command = [sys.executable, "-B", str(demo), "--db", str(db), *args_for_cli]
            proc = subprocess.run(command, cwd=demo_dir, text=True, capture_output=True, check=False)
            stdout = proc.stdout.replace(str(root), "<TEMP>")
            stderr = proc.stderr.replace(str(root), "<TEMP>")
            # `new` emits a human-readable progress line before its JSON body.
            json_start = stdout.find("{")
            try:
                parsed = json.loads(stdout[json_start:]) if json_start >= 0 else None
            except (ValueError, TypeError):
                parsed = None
            scenario_step = len(receipt["scenarios"].setdefault(
                scenario, {"steps": [], "passed": True})["steps"])
            output_matches = True
            if expected == 0:
                check = expected_outputs.get((scenario, scenario_step))
                output_matches = parsed is not None and (check is None or check(parsed))
            elif (scenario, scenario_step) in expected_errors:
                output_matches = expected_errors[(scenario, scenario_step)] in stderr
            entry = receipt["scenarios"].setdefault(scenario, {"steps": [], "passed": True})
            step = {
                "command": ["python", "-B", "demo.py", "--db", "<TEMP>/history.sqlite3", *args_for_cli],
                "expected_exit": expected,
                "actual_exit": proc.returncode,
                "exit_matches": proc.returncode == expected,
                "output_matches": output_matches,
                "stdout_json": parsed,
                "stdout_text": None if parsed is not None else stdout,
                "stderr": stderr,
            }
            entry["steps"].append(step)
            entry["passed"] = entry["passed"] and step["exit_matches"] and step["output_matches"]
        receipt["passed"] = all(item["passed"] for item in receipt["scenarios"].values())
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Receipt written:", output)
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
