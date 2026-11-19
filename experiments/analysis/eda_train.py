import hashlib
import json
from pathlib import Path

import pandas as pd


def main():
    ROOT = Path(__file__).resolve().parents[2]
    SOURCE = next((ROOT / "data/raw").glob("train-*.parquet"))
    OUT = ROOT / "results/eda"
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(SOURCE).copy()
    required = {"text", "label"}

    if not required.issubset(df.columns):
        raise ValueError("Missing required columns")

    valid = df[df["text"].notna()].copy()
    s = valid["text"].astype(str)
    valid["chars"] = s.str.len()
    valid["words"] = s.str.findall("\\S+").str.len()
    valid["question"] = s.str.contains("?", regex=False)
    valid["exclamation"] = s.str.contains("!", regex=False)
    valid["digits"] = s.str.contains("\\d", regex=True)
    valid["newline"] = s.str.contains("\n", regex=False)
    classes = (
        df["label"]
        .value_counts(dropna=False)
        .rename_axis("label")
        .reset_index(name="count")
    )
    classes["percent"] = (classes["count"] / len(df) * 100).round(2)
    classes.to_csv(OUT / "class_distribution.csv", index=False, encoding="utf-8-sig")
    lengths = valid.groupby("label", dropna=False)[["chars", "words"]].agg(
        ["count", "min", "median", "mean", "max"]
    )
    lengths.to_csv(OUT / "lengths_by_label.csv", encoding="utf-8-sig")
    rows = []

    for label, group in valid.groupby("label", dropna=False):
        for name in ["question", "exclamation", "digits", "newline"]:
            rows.append(
                {
                    "label": label,
                    "feature": name,
                    "present": int(group[name].sum()),
                    "absent": int((~group[name]).sum()),
                    "total": len(group),
                    "present_percent": round(group[name].mean() * 100, 2),
                }
            )

    pd.DataFrame(rows).to_csv(
        OUT / "feature_presence_by_label.csv", index=False, encoding="utf-8-sig"
    )
    first = s.str.extract("^\\s*(\\S+)", expand=False).str.casefold()
    counts = first.dropna().value_counts()
    top = counts.head(5)
    first_rows = [
        {"first_token": token, "count": int(count)} for token, count in top.items()
    ]
    first_rows.append(
        {
            "first_token": "[прочие первые токены]",
            "count": int(counts.sum() - top.sum()),
        }
    )
    pd.DataFrame(first_rows).to_csv(
        OUT / "first_token_top5_other.csv", index=False, encoding="utf-8-sig"
    )
    q1 = float(valid["chars"].quantile(0.25))
    q3 = float(valid["chars"].quantile(0.75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outlier = valid[(valid.chars < lower) | (valid.chars > upper)].copy()
    outlier["source_row"] = outlier.index
    outlier[["source_row", "label", "chars", "words"]].to_csv(
        OUT / "length_outlier_candidates.csv", index=False, encoding="utf-8-sig"
    )
    info = {
        "source": SOURCE.name,
        "sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "scope": "train only",
        "rows": len(df),
        "missing_text": int(df.text.isna().sum()),
        "missing_label": int(df.label.isna().sum()),
        "empty_or_whitespace_text": int(s.str.strip().eq("").sum()),
        "exact_duplicates": int(s.duplicated().sum()),
        "normalized_duplicates": int(
            s.str.casefold().str.split().str.join(" ").duplicated().sum()
        ),
        "length_iqr": {
            "q1": q1,
            "q3": q3,
            "lower": lower,
            "upper": upper,
            "candidate_count": len(outlier),
        },
        "first_token_nonempty": int(first.notna().sum()),
    }
    (OUT / "summary.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf8"
    )
    (OUT / "README.md").write_text(
        "# Разведочный анализ train\n\nИсходные данные: только train; метки — исходные классы датасета. Каждая строка соответствует тексту. Длины: символы и последовательности непробельных символов. Признаки пунктуации и цифр — наличие хотя бы одного символа. Доли по классам описывают связь, а не влияние. Пустые и пропущенные значения подсчитаны отдельно.\n\nВыбросы длины отмечены по общему правилу 1,5 IQR и предназначены для ручного просмотра; строки не удалялись. Топ-5 — механический подсчёт первого токена с приведением регистра, «прочие» объединяет оставшиеся значения; это не семантические категории и не определение языка. Для коротких текстов первый токен может быть нерепрезентативен. В таблице выбросов указан исходный индекс строки train, текст остаётся в исходном файле.\n\nЗапуск из папки проекта: `.venv/Scripts/python.exe experiments/analysis/eda_train.py`. Выходные таблицы перезаписываются.\n",
        encoding="utf8",
    )
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
