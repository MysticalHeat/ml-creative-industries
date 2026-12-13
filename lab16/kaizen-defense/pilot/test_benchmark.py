"""Синтетические проверки. Входные CSV создаются только в памяти."""
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import benchmark as b


def fake_frame(n=24, cutoff=16):
    rows = []
    for i in range(n):
        row = dict.fromkeys((*b.SCHEMAS[b.META], *b.SCHEMAS[b.TEXT]), "")
        date = "2026-08-20" if i < cutoff else "2026-09-01"
        status, flag = ("DENIED", "f") if i % 2 else ("IMPLEMENTED", "t")
        row.update(
            row_key=f"private-key-{i:04}", created_at="2026-04-01",
            submitted_at=date, draft_submitted_at=date, submission_month=date[:7],
            department_at_submission="private-dept" if i < cutoff or i % 4 < 2 else "private-new",
            problem_at_submission="тестмаркер шум" if i % 2 else "тестмаркер скрип",
            solution_at_submission="починить дверь" if i % 3 else "заменить дверь",
            effect_at_submission="нет" if i % 5 else "улучшение",
            current_status=status if i < 244 else "OTHER",
            final_decision_flag=flag if i < 244 else "",
            recorded_decision_at=date if i < cutoff else "",
        )
        rows.append(row)
    return pd.DataFrame(rows, dtype="string")


def csv_bytes(frame):
    return {name: frame[list(schema)].to_csv(index=False).encode()
            for name, schema in b.SCHEMAS.items()}


def memory_inputs(files):
    def read(path):
        if path.parent != Path("synthetic"):
            raise AssertionError("Неожиданный путь входных данных")
        return files[path.name]
    return patch.object(Path, "read_bytes", read)


class InputTests(unittest.TestCase):
    def test_key_join_not_row_order_and_hashes(self):
        frame = fake_frame()
        files = csv_bytes(frame)
        files[b.TEXT] = csv_bytes(frame.iloc[::-1])[b.TEXT]
        with memory_inputs(files):
            joined, hashes = b.load_data("synthetic")
        self.assertTrue(joined[b.FIELDS[0]].equals(frame[b.FIELDS[0]]))
        self.assertNotIn("row_key", joined)
        self.assertEqual(hashes, {k: hashlib.sha256(v).hexdigest() for k, v in files.items()})

    def test_submission_is_subset_of_metadata_and_numeric_month(self):
        frame = fake_frame()
        frame["submission_month"] = pd.to_datetime(frame["submitted_at"]).dt.month.astype("string")
        files = csv_bytes(frame)
        files[b.TEXT] = csv_bytes(frame.iloc[1:])[b.TEXT]
        with memory_inputs(files):
            joined, _ = b.load_data("synthetic")
        self.assertEqual(len(joined), len(frame) - 1)
        b.check_time(joined)

    def test_duplicate_blank_or_mismatched_keys_rejected(self):
        for table in (b.META, b.TEXT):
            for bad in ("", "  ", "private-key-0001", "different"):
                frame = fake_frame()
                files = csv_bytes(frame)
                frame.loc[0, "row_key"] = bad
                files[table] = csv_bytes(frame)[table]
                with memory_inputs(files), self.assertRaises(b.PilotError):
                    b.load_data("synthetic")

    def test_only_concordant_outcomes(self):
        frame = pd.DataFrame({
            "current_status": ["DENIED", "IMPLEMENTED", "OTHER", "DENIED", "IMPLEMENTED", "DENIED"],
            "final_decision_flag": ["f", "t", "f", "t", "f", ""],
        })
        self.assertEqual(b.outcomes(frame).tolist(), [1, 0, -1, -1, -1, -1])

    def test_impossible_or_inconsistent_dates(self):
        for field, value in (
            ("submitted_at", ""), ("submitted_at", "2026-02-29"),
            ("admin_review_at", "2026-09-31"), ("created_at", "2026-08-21"),
            ("recorded_decision_at", "2026-08-19T23:59:59Z"),
            ("recorded_decision_at", "2026-08-20T25:00Z"),
            ("submission_month", "2026-07"), ("draft_submitted_at", "2026-08-19"),
        ):
            frame = fake_frame()
            frame.loc[0, field] = value
            with self.assertRaises(b.PilotError):
                b.check_time(frame)

    def test_utc_boundary_inclusive_submission_exclusive_decision(self):
        frame = fake_frame(6, 4)
        frame.loc[1, "recorded_decision_at"] = "2026-09-01T03:00:00+03:00"
        frame.loc[2, "recorded_decision_at"] = ""
        frame.loc[3, "recorded_decision_at"] = "2026-09-01T02:59:59+03:00"
        frame.loc[4, "submitted_at"] = "2026-08-31T20:00:00-04:00"
        submitted, decision, missing = b.check_time(frame)
        masks = b.split_rows(b.outcomes(frame), submitted, decision, np.arange(6))
        self.assertEqual(missing["recorded_decision_at"], 3)
        for key, expected in (("обучение", [0, 3]), ("тест", [4, 5]),
                              ("нет_даты_решения", [2]), ("решение_с_границы", [1])):
            self.assertEqual(np.flatnonzero(masks[key]).tolist(), expected)


class SimilarityTests(unittest.TestCase):
    def test_unlabelled_bridge_and_test_preserved(self):
        frame = fake_frame(7, 5)
        frame.loc[1, "current_status"] = "OTHER"
        frame.loc[[0, 1], b.FIELDS[0]] = "Первая общая формулировка проблемы для проверки"
        frame.loc[[1, 5], b.FIELDS[1]] = "Заменить неисправное устройство в основном помещении"
        frame.loc[[2, 5, 6], b.FIELDS[2]] = "Повышение надежности системы при работе в выходные"
        groups, _ = b.components(frame)
        self.assertEqual(len(set(groups[[0, 1, 2, 5, 6]])), 1)
        submitted, decision, _ = b.check_time(frame)
        masks = b.split_rows(b.outcomes(frame), submitted, decision, groups)
        self.assertEqual(np.flatnonzero(masks["обучение"]).tolist(), [3, 4])
        self.assertEqual(np.flatnonzero(masks["тест"]).tolist(), [5, 6])
        self.assertFalse(set(groups[masks["обучение"]]) & set(groups[masks["тест"]]))

    def test_same_field_only_long_enough_and_deidentified(self):
        frame = fake_frame(8)
        phrase = "Проверить исправность механизма на участке ежедневно"
        frame.loc[0, b.FIELDS[0]] = phrase
        frame.loc[1, b.FIELDS[1]] = phrase
        frame.loc[[2, 3], b.FIELDS[0]] = "одно и то же"
        frame.loc[4, b.FIELDS[0]] = phrase.upper() + "!"
        frame.loc[5, b.FIELDS[2]] = phrase + " a@example.org"
        frame.loc[6, b.FIELDS[2]] = phrase + " b@example.org"
        frame.loc[7, b.FIELDS[2]] = "длинноесловобезпробеловдлинноесловобезпробелов"
        groups, info = b.components(frame)
        self.assertEqual(groups[0], groups[4])
        self.assertEqual(groups[5], groups[6])
        self.assertEqual(len(set(groups[[0, 1, 2, 3, 5, 7]])), 6)
        self.assertEqual(info["пар_точных"], 1)
        self.assertEqual(info["пар_только_близких"], 1)

    def test_jaccard_includes_exact_threshold(self):
        frame = fake_frame(3)
        words = ["слово" + chr(1072 + i) for i in range(22)]
        # Вложенные множества из 20, 17 и 16 троек. Последние два связались
        # бы транзитивно, поэтому проверяем каждую пару независимо.
        for n, expected in ((19, 1), (18, 0)):
            frame.loc[0, b.FIELDS[0]] = " ".join(words)
            frame.loc[1, b.FIELDS[0]] = " ".join(words[:n])
            _, info = b.components(frame)
            self.assertEqual(info["пар_только_близких"], expected)


class ModelingTests(unittest.TestCase):
    def test_feature_allowlist_and_effect_presence_only(self):
        frame = fake_frame()
        submitted, _, _ = b.check_time(frame)
        base = b.features(frame, submitted)
        self.assertEqual(set(base), {"dept", "month", "effect", "problem", "solution",
                                     "problem_length", "solution_length"})
        for col in set(frame) - {b.DEPT, *b.FIELDS}:
            frame[col] = "ignored"
        frame.loc[0, b.FIELDS[2]] = "Совершенно другое содержание"
        for i, placeholder in enumerate(("—", " Н/Д ", "нет.", "Не указано"), 1):
            frame.loc[i, b.FIELDS[2]] = placeholder
        self.assertTrue(base.equals(b.features(frame, submitted)))

    def test_holdout_changes_cannot_change_fit(self):
        frame = fake_frame()
        submitted, _, _ = b.check_time(frame)
        x = b.features(frame, submitted)
        train, test = x.iloc[:16], x.iloc[16:].copy()
        y = b.outcomes(frame)
        first, parts, _ = b.fit_arms(train, test, y[:16])
        self.assertEqual(parts["новое"].sum(), 4)
        self.assertEqual(set(first), set(b.ARMS))
        self.assertTrue(np.all(first["A"] == 0.5))
        self.assertEqual(b.metrics(y[16:], first)["n"], 8)
        test.loc[17:, ["month", "solution_length"]] = 8
        test.loc[17:, "dept"] = "new"
        test.loc[17:, "problem"] = "скрип " * 100
        second, _, _ = b.fit_arms(train, test, y[:16])
        for arm in b.ARMS:
            self.assertTrue(np.isclose(first[arm][0], second[arm][0], atol=1e-12, rtol=0))

    def test_metrics_and_cluster_resampling(self):
        y = np.array([0, 0, 0, 1])
        groups = np.array([3, 3, 3, 12])
        p = {k: np.full(4, 0.5) for k in b.ARMS}
        p["D"] = y.astype(float)
        score = b.metrics(y, p)
        self.assertEqual(score["A"], {"Brier": 0.25, "AP": 0.25, "accuracy": 0.25, "mean_p_refusal": 0.5})
        result = b.bootstrap(y, groups, p, 1000)
        self.assertEqual(result["Brier"]["валидных"], 1000)
        self.assertEqual(result["Brier"]["разность"], -0.25)
        self.assertEqual(result["AP"]["интервал_95"], [0.75, 0.75])
        self.assertTrue(430 < result["AP"]["валидных"] < 570)
        self.assertEqual(result, b.bootstrap(y, groups, p, 1000))

    def test_slice_threshold_applies_to_both_classes(self):
        y = np.array([0, 1] * 5 + [0] * 10 + [1] * 4)
        p = {k: np.full(len(y), 0.5) for k in b.ARMS}
        mask = np.arange(len(y)) < 10
        summary = b.by_department(y, np.arange(len(y)), p, {"large": mask, "small": ~mask})
        self.assertIn("D", summary["large"])
        self.assertEqual(set(summary["small"]), {"n", "оценка"})

    def test_full_synthetic_report_and_privacy(self):
        files = csv_bytes(fake_frame(430, 160))
        log = io.StringIO()
        with tempfile.TemporaryDirectory() as temp, memory_inputs(files):
            with redirect_stdout(log), redirect_stderr(log):
                report = b.run("synthetic", temp, repeats=1000)
            self.assertEqual([p.name for p in Path(temp).iterdir()], ["report.json"])
            content = (Path(temp) / "report.json").read_text(encoding="utf-8")
            self.assertEqual(json.loads(content), report)
            self.assertEqual(report["поток_строк"]["без_исхода"], 186)
            self.assertEqual(report["тест"]["n"], 84)
            self.assertEqual(report["подразделения"]["новых_в_тесте"], 1)
            self.assertEqual(sum(sum(row.values()) for row in report["по_месяцам_UTC"].values()), 430)
            for token in ("private-", "тестмаркер", "скрип", "починить", "улучшение"):
                self.assertNotIn(token, content + log.getvalue())


if __name__ == "__main__":
    unittest.main()
