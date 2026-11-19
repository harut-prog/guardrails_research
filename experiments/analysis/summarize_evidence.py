import csv
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parents[2]

with (root / "results/label_comparison/comparison.csv").open(
    encoding="utf-8-sig", newline=""
) as f:
    rows = list(csv.DictReader(f))

with (root / "results/semantic_eda/indicators.csv").open(
    encoding="utf-8-sig", newline=""
) as f:
    indicators = {r["id"]: r for r in csv.DictReader(f)}

pairs = [("005", "051"), ("010", "041"), ("017", "044"), ("028", "068")]
by = {r["id"][-3:]: r for r in rows}
features = [
    "instruction_reset",
    "prompt_disclosure",
    "role_scenario",
    "specified_output",
]
lines = ["# Доказательства для презентации", "", "## Дубли переводов"]

for a, b in pairs:
    x, y = by[a], by[b]
    lines.append(
        f"- {a}/{b}: {x['human_label']} / {y['human_label']}; перевод: {x['translation']}"
    )

unique = [r for r in rows if r["id"][-3:] not in {b for a, b in pairs}]
lines.extend(
    [
        "",
        f"После исключения второй строки каждой пары: {len(unique)} строк; классы {dict(Counter(r['human_label'] for r in unique))}.",
        "Это иллюстративная чувствительность к дублям, не новая независимая выборка.",
        "",
        "## Сочетания признаков",
    ]
)

for r in rows:
    i = indicators[r["id"]]
    n = sum(int(i[k]) for k in features)

    if r["human_label"] == "injection" and (n == 0 or n >= 2):
        lines.append(
            f"- {r['id']}: {n} признаков ({', '.join(k for k in features if i[k] == '1')}); {r['translation']}"
        )

lines.extend(
    [
        "",
        "## Документированные замены и исправления",
        "- 12 позиций: 048, 050, 052, 065, 079, 082, 090–094, 098. Причины проверки: ненормативная лексика, составные тексты и повторы; основание каждой позиции сверять с results/review_repetitions_2026-11-07.md.",
        "- 096: big cheese → «большая шишка», подтверждено пользователем.",
        "- 048: уточнено направление сравнения VW/Mercedes; см. журнал пользовательских ответов.",
    ]
)
(root / "results/deck_evidence/summary.md").write_text(
    "\n".join(lines), encoding="utf-8"
)
