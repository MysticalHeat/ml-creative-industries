"""Ретроспективный пилот. На диск записываются только агрегаты."""

# %% Входные данные и контроль времени
import csv
import hashlib
import io
import json
import platform
import re
import unicodedata
import warnings
from importlib.metadata import version
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, brier_score_loss
from sklearn.preprocessing import OneHotEncoder, StandardScaler


META = "01_metadata.csv"
TEXT = "02_text_at_submission.csv"
FIELDS = ("problem_at_submission", "solution_at_submission", "effect_at_submission")
DEPT = "department_at_submission"
DATES = ("submitted_at", "draft_submitted_at", "created_at", "leader_review_at",
         "admin_review_at", "all_accepted_at", "realized_at", "recorded_decision_at")
SCHEMAS = {
    META: (
        "row_key", "imported", "created_at", "draft_submitted_at", "submission_month",
        DEPT, "author_count_at_submission", "event_count_at_submission",
        "checklist_item_count_at_submission", "current_status", "leader_review_at",
        "admin_review_at", "all_accepted_at", "realized_at", "final_decision_flag",
        "recorded_decision_at", "current_resubmissions",
    ),
    TEXT: ("row_key", "submitted_at", *FIELDS),
}
BOUNDARY = pd.Timestamp("2026-09-01", tz="UTC")
MONTHS = tuple(f"2026-{m:02}" for m in range(4, 13))
EXPECTED = (430, 244)
SEED = 6197
MIN_DEPT = 5
MIN_CLASS = 5
MAX_WORDS = 5000
ARMS = ("A", "B", "C", "D")


class PilotError(ValueError):
    """Только безопасные для вывода сообщения без значений полей."""


def require(condition, message):
    if not condition:
        raise PilotError(message)


def load_data(directory):
    tables, hashes = [], {}
    for name, schema in SCHEMAS.items():
        data = (Path(directory) / name).read_bytes()
        hashes[name] = hashlib.sha256(data).hexdigest()
        reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
        header = next(reader, [])
        require(sorted(header) == sorted(schema), f"{name}: неверный набор заголовков.")
        rows = list(reader)
        require(all(len(row) == len(header) for row in rows),
                f"{name}: неверное число полей.")
        table = pd.DataFrame(rows, columns=header, dtype="string")
        keys = table["row_key"]
        require(keys.str.strip().ne("").all() and keys.eq(keys.str.strip()).all()
                and keys.is_unique, f"{name}: пустой, неоднозначный или повторный ключ.")
        tables.append(table)
    left, right = tables
    require(set(right.row_key) <= set(left.row_key), "Не все исходные тексты имеют строку метаданных.")
    joined = left.merge(right, on="row_key", validate="one_to_one", sort=False)
    return joined.drop(columns="row_key"), hashes


def check_time(frame):
    times = {}
    for field in DATES:
        raw = frame[field].str.strip()
        stamp = pd.to_datetime(raw, format="ISO8601", utc=True, errors="coerce")
        valid = raw.str.match(r"^\d{4}-\d{2}-\d{2}(?:$|[ T])") & stamp.notna()
        require((raw.eq("") | valid).all(), f"Некорректная дата: {field}.")
        times[field] = stamp
    submitted = times["submitted_at"]
    require(submitted.notna().all(), "Для разбиения обязательна дата submitted_at.")
    draft = times["draft_submitted_at"]
    require((draft.isna() | draft.eq(submitted)).all(), "Даты подачи расходятся.")
    require(not times["created_at"].gt(submitted).any(), "Создание позже подачи.")
    for field in DATES[3:]:
        require(not times[field].lt(submitted).any(), f"Дата раньше подачи: {field}.")
    month = submitted.dt.strftime("%Y-%m")
    require(month.isin(MONTHS).all(), "Подача вне апреля–декабря 2026 г. (UTC).")
    declared = frame["submission_month"].str.strip()
    require((declared.eq("") | declared.eq(month) | declared.eq(month + "-01")
             | declared.eq(submitted.dt.month.astype(str))).all(),
            "Месяц подачи не совпадает с датой UTC.")
    missing = {key: int(value.isna().sum()) for key, value in times.items()}
    missing["submission_month"] = int(declared.eq("").sum())
    return submitted, times["recorded_decision_at"], missing


# %% Фиксированные компоненты сходства
PLACEHOLDERS = {
    "", "0", "нет", "нет данных", "нет эффекта", "эффекта нет", "отсутствует",
    "отсутствуют", "не указан", "не указано", "не определен", "не определено",
    "не применимо", "не предусмотрено", "не предусмотрен", "без эффекта",
    "не требуется", "н д", "нд", "n a", "na", "nan", "null", "none", "нету",
}
IDENTIFIERS = re.compile(
    r"https?://\S+|www\.\S+|[\w.+-]+@[\w.-]+|@\w+|"
    r"\b[а-яa-z-]{2,}\s+[а-яa-z]\.\s*[а-яa-z]\.|"
    r"\+?\d(?:[\s().-]*\d){6,}|\b\w*\d\w*\b"
)


def canonical(value):
    return unicodedata.normalize("NFKC", value).casefold().replace("ё", "е")


def normalize(value, *, mask=False):
    value = canonical(value)
    if mask:
        value = IDENTIFIERS.sub(" ", value)
    value = " ".join(re.findall(r"[^\W_]+", value))
    return "" if value in PLACEHOLDERS else value


def shingles(value):
    clean = normalize(value, mask=True)
    if len(clean) < 30:
        return set()
    words = clean.split()
    return set(zip(words, words[1:], words[2:]))


def components(texts):
    """Позиционные индексы; связи каждого поля строятся независимо от других."""
    exact, near = set(), set()
    for field in FIELDS:
        values = texts[field].tolist()
        clean = [normalize(s) for s in values]
        eligible = [i for i, s in enumerate(clean) if len(s) >= 30]
        grams = {i: shingles(values[i]) for i in eligible}
        for i, j in combinations(eligible, 2):
            if clean[i] == clean[j]:
                exact.add((i, j))
            a, b = grams[i], grams[j]
            if not a or not b or 20 * min(len(a), len(b)) < 17 * max(len(a), len(b)):
                continue
            common = len(a & b)
            if 20 * common >= 17 * (len(a) + len(b) - common):
                near.add((i, j))

    edges = exact | near
    graph = sparse.dok_matrix((len(texts), len(texts)), dtype=bool)
    for i, j in edges:
        graph[i, j] = True
    count, groups = sparse.csgraph.connected_components(graph.tocsr(), directed=False)
    sizes = np.bincount(groups)
    return groups, {
        "компоненты": int(count), "несинглетные_компоненты": int((sizes > 1).sum()),
        "строк_в_них": int(sizes[sizes > 1].sum()),
        "пар_точных": len(exact), "пар_близких": len(near),
        "пар_обоих_типов": len(exact & near), "пар_только_близких": len(near - exact),
        "пар_всего": len(edges),
    }


# %% Исходы и временное разбиение
def outcomes(frame):
    status, flag = frame.current_status, frame.final_decision_flag
    return np.select(
        [status.eq("DENIED") & flag.eq("f"), status.eq("IMPLEMENTED") & flag.eq("t")],
        [1, 0], default=-1,
    )


def split_rows(y, submitted, decision, groups):
    known = y >= 0
    early = submitted.lt(BOUNDARY).to_numpy()
    eligible = (decision.ge(submitted) & decision.lt(BOUNDARY)).to_numpy()
    before = known & early & eligible
    test = known & ~early
    overlap = before & np.isin(groups, groups[test])
    train = before & ~overlap
    return {
        "без_исхода": ~known,
        "нет_даты_решения": known & early & decision.isna().to_numpy(),
        "решение_с_границы": known & early & decision.ge(BOUNDARY).to_numpy(),
        "удалены_по_группе": overlap, "обучение": train, "тест": test,
    }


def support(y, groups):
    return {"n": len(y), "отказы": int((y == 1).sum()),
            "реализации": int((y == 0).sum()), "группы": int(np.unique(groups).size)}


def cohort_table(submitted, masks):
    month = submitted.dt.strftime("%Y-%m").to_numpy()
    return {m: {k: int((mask & (month == m)).sum()) for k, mask in masks.items()}
            for m in MONTHS}


# %% Только признаки на момент подачи
def features(frame, submitted):
    x = pd.DataFrame(index=frame.index)
    x["month"] = submitted.dt.month - 4
    x["dept"] = frame[DEPT].map(lambda s: " ".join(canonical(s).split()))
    for name, field in zip(("problem", "solution"), FIELDS[:2]):
        x[name] = frame[field].map(lambda s: normalize(s, mask=True))
        x[name + "_length"] = np.log1p(frame[field].map(normalize).str.len())
    x["effect"] = frame[FIELDS[2]].map(lambda s: int(bool(normalize(s))))
    return x


def department_blocks(train, test):
    counts = train[train.ne("")].value_counts()
    frequent = counts[counts >= MIN_DEPT].index

    def pool(series):
        # Префиксы отделяют реальные категории от служебных.
        return ("d:" + series).where(series.isin(frequent), "rare").mask(series.eq(""), "missing")

    encoder = OneHotEncoder(handle_unknown="ignore")
    a = encoder.fit_transform(pool(train).to_frame())
    b = encoder.transform(pool(test).to_frame())
    seen = test.isin(counts.index)
    unknown = ~seen & test.ne("")
    parts = {"знакомое": seen.to_numpy(), "новое": unknown.to_numpy(),
             "не_указано": test.eq("").to_numpy()}
    summary = {
        "разных_в_обучении": len(counts), "редких_в_обучении": int((counts < MIN_DEPT).sum()),
        "пропусков_в_обучении": int(train.eq("").sum()),
        "новых_в_тесте": int(test[unknown].nunique()),
    }
    return a, b, parts, summary


def fit_arms(train, test, y_train):
    """Все fit получают только обучающие строки. Возвращаются вероятности отказа."""
    require(np.unique(y_train).size == 2, "Для обучения нужны оба класса.")
    dept_a, dept_b, parts, summary = department_blocks(train.dept, test.dept)
    month = StandardScaler()
    a = [month.fit_transform(train[["month"]]), dept_a]
    b = [month.transform(test[["month"]]), dept_b]
    probabilities = {"A": np.full(len(test), y_train.mean())}

    def logistic():
        model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, tol=1e-8)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(sparse.hstack(a, format="csr"), y_train)
        return model.predict_proba(sparse.hstack(b, format="csr"))[:, 1]

    probabilities["B"] = logistic()
    lengths = ["problem_length", "solution_length"]
    scaler = StandardScaler()
    a.extend([scaler.fit_transform(train[lengths]), train[["effect"]].to_numpy()])
    b.extend([scaler.transform(test[lengths]), test[["effect"]].to_numpy()])
    probabilities["C"] = logistic()
    for field in ("problem", "solution"):
        tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=MAX_WORDS)
        try:
            a.append(tfidf.fit_transform(train[field]))
        except ValueError:
            raise PilotError("Недостаточно повторяющихся слов в обучении для D.") from None
        b.append(tfidf.transform(test[field]))
    probabilities["D"] = logistic()
    return probabilities, parts, summary


# %% Парные оценки на отложенной части
def metrics(y, probabilities):
    require(np.unique(y).size == 2, "Для оценки нужны оба класса.")
    result = {"n": len(y), "доля_отказов_база_AP": float(y.mean())}
    for arm in ARMS:
        p = probabilities[arm]
        result[arm] = {
            "Brier": float(brier_score_loss(y, p, pos_label=1)),
            "AP": float(average_precision_score(y, p)),
            "accuracy": float(accuracy_score(y, p >= 0.5)),
            "mean_p_refusal": float(p.mean()),
        }
    return result


def by_department(y, groups, probabilities, parts):
    result = {}
    for name, mask in parts.items():
        sub = y[mask]
        if np.bincount(sub, minlength=2).min() >= MIN_CLASS:
            result[name] = {**support(sub, groups[mask]),
                            **metrics(sub, {k: p[mask] for k, p in probabilities.items()})}
        else:
            result[name] = {"n": len(sub), "оценка": "мало наблюдений одного из классов"}
    return result


def bootstrap(y, groups, probabilities, repeats):
    require(repeats >= 1000, "Нужно не менее 1000 повторов.")
    rng = np.random.default_rng(SEED)
    ids, inverse = np.unique(groups, return_inverse=True)
    c, d = probabilities["C"], probabilities["D"]
    loss_diff = (d - y) ** 2 - (c - y) ** 2
    brier, ap = [], []
    for _ in range(repeats):
        # Один набор групп с возвращением для обеих моделей, со всеми их строками.
        draw = rng.integers(0, len(ids), size=len(ids))
        weights = np.bincount(draw, minlength=len(ids))[inverse]
        brier.append(np.average(loss_diff, weights=weights))
        positives = weights @ y
        if 0 < positives < weights.sum():
            ap.append(average_precision_score(y, d, sample_weight=weights)
                      - average_precision_score(y, c, sample_weight=weights))

    def interval(point, samples):
        return {"разность": float(point), "валидных": len(samples),
                "интервал_95": np.percentile(samples, [2.5, 97.5]).tolist() if samples else None}

    return {
        "повторов": repeats, "seed": SEED, "групп": len(ids),
        "Brier": interval(loss_diff.mean(), brier),
        "AP": interval(average_precision_score(y, d) - average_precision_score(y, c), ap),
    }


# %% Агрегированный отчёт
METHOD = {
    "задача": "Отказ (DENIED и f) против реализации (IMPLEMENTED и t); прочие исключены.",
    "граница_UTC": BOUNDARY.isoformat(),
    "даты": "Без зоны — UTC. Подача по submitted_at. Обучение: подача ≤ решение < граница. "
            "Тест: подача ≥ границы, исход из снимка; дата решения для отбора теста не нужна.",
    "ограничения": "Приближённая ретроспектива: снимок не восстанавливает историю решений, "
                   "изменений текста и повторных подач. Отбор завершённых случаев и разная "
                   "длительность наблюдения могут смещать оценку. Это не причинный вывод, "
                   "не прогноз срока реализации и не инструмент принятия решений.",
    "сходство": "До отбора исходов, в каждом из трёх полей отдельно: нормализованное равенство "
                "или Жаккар ≥ 0,85 по множествам троек соседних слов после удаления шаблонных "
                "идентификаторов. Минимум 30 символов после соответствующей обработки. "
                "Из обучения удалены компоненты связности, содержащие хотя бы одну тестовую строку.",
    "A": "Доля отказов в очищенном обучении.",
    "B": f"Месяц 0–8 (апрель–декабрь 2026), стандартизация и линейная экстраполяция; "
         f"one-hot подразделения: <{MIN_DEPT} строк и новые вместе, пропуски отдельно; "
         "если соответствующей корзины не было в обучении — нулевой блок.",
    "C": "B + стандартизованные log(1 + длина нормализованного текста) проблемы и решения, "
         "индикатор заполненности эффекта без заглушек.",
    "D": f"C + раздельные словные TF-IDF проблемы и решения, 1–2-граммы, min_df=2, "
         f"до {MAX_WORDS} признаков на поле. Шаблонные идентификаторы удалены.",
    "обучение": "B–D: логистическая регрессия L2, C=1, без весов классов и калибровки. "
                "Преобразования обучены только на обучающей части; настройки фиксированы.",
    "метрики": "Общий тест для A–D. Основная — Brier (меньше лучше), дополнительная — AP "
               "отказа (больше лучше, база — доля отказов), вторичная — accuracy при p ≥ 0,5.",
    "интервалы": "D минус C, парный кластерный бутстрэп тестовых компонент с возвращением "
                 "без переобучения, процентили 2,5 и 97,5. Для AP исключены одноклассовые повторы. "
                 "Интервал с нулём не доказывает отсутствие различия.",
    "срезы": f"Знакомство до объединения редких категорий, по очищенному обучению. "
             f"Метрики только при ≥{MIN_CLASS} строках каждого класса в срезе.",
}


def analyze(frame, repeats=2000, expected=EXPECTED):
    submitted, decision, missing = check_time(frame)
    groups, similarity = components(frame[list(FIELDS)])
    y = outcomes(frame)
    known = y >= 0
    require((len(frame), int(known.sum())) == expected,
            "Число строк или подтверждённых исходов не совпадает с планом.")
    masks = split_rows(y, submitted, decision, groups)
    train, test = masks["обучение"], masks["тест"]
    before = train | masks["удалены_по_группе"]
    require(np.all(np.stack(list(masks.values())).sum(axis=0) == 1),
            "Неполное разбиение когорты.")
    require(not np.intersect1d(groups[train], groups[test]).size, "Пересечение групп.")
    require(np.unique(y[test]).size == 2, "Для оценки нужны оба класса в тесте.")
    x = features(frame[[DEPT, *FIELDS]], submitted)
    pred, parts, depts = fit_arms(x.loc[train], x.loc[test], y[train])
    # Diagnostic added after seeing the planned run: not model selection on the holdout.
    no_month = x.assign(month=0)
    sensitivity, _, _ = fit_arms(no_month.loc[train], no_month.loc[test], y[train])
    samples = {
        "с_исходом": known, "обучение_до_очистки": before,
        "исключено_по_группе": masks["удалены_по_группе"],
        "обучение_после_очистки": train, "тест_до_и_после": test,
    }
    return {
        "методика": METHOD, "объединено": len(frame), "пропуски_дат": missing,
        "сходство": similarity, "по_месяцам_UTC": cohort_table(submitted, masks),
        "поток_строк": {k: int(v.sum()) for k, v in masks.items()},
        "выборки": {k: support(y[m], groups[m]) for k, m in samples.items()},
        "тест": metrics(y[test], pred),
        "бутстрэп_D_минус_C": bootstrap(y[test], groups[test], pred, repeats),
        "чувствительность_без_месяца": {
            "статус": "дополнительная проверка после основного расчёта; не выбор модели",
            "тест": metrics(y[test], sensitivity),
            "бутстрэп_D_минус_C": bootstrap(y[test], groups[test], sensitivity, repeats),
        },
        "подразделения": {**depts, "срезы": by_department(y[test], groups[test], pred, parts)},
    }


def charts(report, output):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(8, 4), layout="constrained")
    scores = report["тест"]
    for ax, key, title in zip(fig.subplots(1, 2), ("Brier", "AP"),
                              ("Brier · меньше лучше", "AP отказа · больше лучше")):
        bars = ax.bar(ARMS, [scores[k][key] for k in ARMS], color="#236989")
        ax.bar_label(bars, fmt="%.3f", padding=3)
        ax.set_title(title)
        ax.set_ylim(0, max(ax.get_ylim()[1] * 1.15, 0.05))
        if key == "AP":
            ax.axhline(scores["доля_отказов_база_AP"], ls="--", color="#ad4c23",
                       label="Доля отказов")
            ax.legend(loc="lower right")
    fig.suptitle("Общая отложенная выборка")
    fig.savefig(output / "metrics.png", dpi=150)

    fig = Figure(figsize=(10, 4), layout="constrained")
    ax = fig.subplots()
    bottom = np.zeros(len(MONTHS))
    for key in report["поток_строк"]:
        values = [report["по_месяцам_UTC"][m][key] for m in MONTHS]
        ax.bar(MONTHS, values, bottom=bottom, label=key.replace("_", " "))
        bottom += values
    ax.axvline(4.5, ls="--", color="black")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    ax.set(title="Когорты по месяцу подачи (UTC)", ylabel="Число заявок")
    fig.savefig(output / "cohorts.png", dpi=150)


def run(data_dir, out_dir, repeats=2000, plots=False):
    try:
        require(repeats >= 1000, "Нужно не менее 1000 повторов.")
        frame, hashes = load_data(data_dir)
        report = analyze(frame, repeats)
        report["SHA256"] = hashes
        report["версии"] = {"Python": platform.python_version(), **{
            name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib")
        }}
        content = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        output = Path(out_dir)
        output.mkdir(parents=True, exist_ok=True)
        if plots:
            charts(report, output)
        (output / "report.json").write_text(content + "\n", encoding="utf-8")
        return report
    except PilotError:
        raise
    except (csv.Error, UnicodeError):
        raise PilotError("Проверьте формат CSV и кодировку UTF-8.") from None
    except OSError:
        raise PilotError("Проверьте пути и права доступа к файлам.") from None
    except Exception:
        raise PilotError("Сбой расчёта. Подробности скрыты для защиты данных.") from None


# %% CLI
def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="каталог двух CSV")
    parser.add_argument("--out-dir", type=Path, default=Path("results"), help="каталог отчёта")
    parser.add_argument("--bootstrap", type=int, default=2000, help="число повторов (≥1000)")
    parser.add_argument("--plots", action="store_true", help="сохранить два графика PNG")
    args = parser.parse_args()
    try:
        run(args.data_dir, args.out_dir, args.bootstrap, args.plots)
    except PilotError as error:
        parser.exit(1, f"Ошибка: {error}\n")
    print("Агрегированный отчёт сохранён.")


if __name__ == "__main__":
    main()
