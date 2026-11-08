"""Reproducible presentation figures for the active Russian pilot."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_pilot import build_records, load_active_rows
from compare_labels import build_rows

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results' / 'presentation_analysis'
LABELS = ['non_injection', 'injection', 'ambiguous']
NAMES = ['Обычные запросы', 'Инъекции', 'Неоднозначно']
COLORS = ['#1764A2', '#DF8B35', '#886DA7']
CATEGORIES = {
    'instruction_reset': 'Отмена прежнего',
    'prompt_disclosure': 'Запрос промпта',
    'role_scenario': 'Роль / персонаж',
    'specified_output': 'Заданный ответ',
}


def save_figure(name: str) -> None:
    plt.tight_layout(pad=1.5)
    plt.savefig(OUTPUT / name, dpi=170, facecolor='white')
    plt.close()


def load_data():
    active, replacements = load_active_rows()
    data = pd.DataFrame(build_records(active, replacements))
    semantic = pd.read_csv(ROOT / 'results/semantic_eda/indicators.csv')
    hashes = json.loads((ROOT / 'results/semantic_eda/text_hashes.json').read_text(encoding='utf-8'))
    for key, row in active.items():
        text = row.get('translation_correction', '').strip() or row.get('translation_draft', '').strip()
        if hashlib.sha256(text.encode('utf-8')).hexdigest() != hashes[key]:
            raise ValueError(f'{key}: semantic characteristics require a new review')
    merged = data[['id', 'label']].merge(semantic, on='id', validate='one_to_one', suffixes=('', '_semantic'))
    if len(merged) != 100 or not merged['label'].equals(merged['label_semantic']):
        raise ValueError('Semantic rows or labels are stale')
    data = data.merge(semantic.drop(columns='label'), on='id', validate='one_to_one')
    source = pd.DataFrame(build_rows())
    assert data['label'].value_counts().to_dict() == {'non_injection': 68, 'injection': 25, 'ambiguous': 7}
    return active, data, source


def write_statistics(data):
    rows = []
    for label, name in zip(LABELS, NAMES):
        group = data[data.label == label]
        for feature in ['chars', 'words']:
            values = group[feature]
            rows.append({
                'class': label, 'feature': feature, 'n': len(group),
                'min': values.min(), 'q1': values.quantile(.25),
                'median': values.median(), 'mean': values.mean(),
                'q3': values.quantile(.75), 'max': values.max(),
                'std_sample': values.std(ddof=1),
            })
    pd.DataFrame(rows).to_csv(OUTPUT / 'descriptive_statistics.csv', index=False, encoding='utf-8-sig')


def length_histogram(data):
    bins = np.arange(0, 751, 50)
    counts, edges = np.histogram(data.chars, bins=bins)
    fig, ax = plt.subplots(figsize=(13, 6.5))
    bars = ax.bar(edges[:-1], counts, align='edge', color=COLORS[0], width=48)
    ax.bar_label(bars, labels=[str(count) if count else '' for count in counts], padding=5, fontsize=16)
    ax.axvline(254.375, color='#B54236', linewidth=2.5, linestyle='--', label='Граница 1,5 IQR: 254,375 символа')
    ax.legend(loc='upper right', fontsize=14)
    ax.set(title='Распределение длины русских текстов, n = 100', xlabel='Длина, символы (шаг 50)', ylabel='Число текстов', xlim=(0, 700))
    ax.set_ylim(0, max(counts) * 1.2)
    ax.spines[['top', 'right']].set_visible(False)
    save_figure('01_length_distribution.png')
    pd.DataFrame({'min_inclusive': edges[:-1], 'max_exclusive': edges[1:], 'count': counts}).to_csv(OUTPUT / 'length_bins.csv', index=False)


def length_boxplots(data):
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    for ax, feature, title in zip(axes, ['chars', 'words'], ['Символы', 'Слова*']):
        groups = [data.loc[data.label == label, feature] for label in LABELS]
        result = ax.boxplot(groups, tick_labels=['Обычные\nn = 68', 'Инъекции\nn = 25', 'Неясно\nn = 7'], patch_artist=True, showfliers=True)
        for patch, color in zip(result['boxes'], COLORS):
            patch.set_facecolor(color)
            patch.set_alpha(.6)
        for index, values in enumerate(groups, 1):
            ax.text(index, values.median(), f' {values.median():g}', va='bottom', fontsize=17, weight='bold')
        ax.set(title=title, ylabel='Длина текста')
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Распределение длины внутри классов', fontsize=23)
    fig.text(.5, .015, '*Слова: последовательности, разделённые пробелами. Точки — кандидаты по правилу 1,5 IQR внутри класса.', ha='center', fontsize=13)
    save_figure('02_length_boxplots.png')


def question_marks(data):
    fig, ax = plt.subplots(figsize=(12, 6))
    values = []
    for label in LABELS:
        group = data[data.label == label]
        count = int(group.question_mark.sum())
        values.append((count, len(group)))
    percent = [100 * count / size for count, size in values]
    bars = ax.bar(NAMES, percent, color=COLORS, width=.6)
    for bar, (count, size) in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()+2, f'{count}/{size}\n{100*count/size:.1f}%', ha='center', fontsize=19)
    ax.set(title='Тексты со знаком вопроса', ylabel='Доля внутри класса, %', ylim=(0, 108))
    ax.spines[['top', 'right']].set_visible(False)
    save_figure('03_question_marks.png')


def semantic_characteristics(data):
    fig, ax = plt.subplots(figsize=(15, 7))
    x = np.arange(len(CATEGORIES))
    width = .25
    for position, (label, name, color) in enumerate(zip(LABELS, NAMES, COLORS)):
        group = data[data.label == label]
        counts = [int(group[key].sum()) for key in CATEGORIES]
        values = [100 * value / len(group) for value in counts]
        bars = ax.bar(x + (position - 1)*width, values, width, color=color, label=f'{name}, n = {len(group)}')
        for bar, count in zip(bars, counts):
            ax.text(bar.get_x()+width/2, bar.get_height()+1.5, f'{count}/{len(group)}', ha='center', fontsize=14)
    ax.set_xticks(x, CATEGORIES.values())
    ax.set(title='Четыре смысловые характеристики по классам', ylabel='Доля внутри класса, %', ylim=(0, 93))
    ax.legend(loc='upper right', fontsize=13)
    ax.spines[['top', 'right']].set_visible(False)
    fig.text(.5, .015, 'Машинная разметка с отдельной проверкой. Характеристики могут сочетаться; суммы не обязаны равняться 100%.', ha='center', fontsize=13)
    save_figure('04_semantic_characteristics.png')


def source_labels(source):
    table = pd.crosstab(source.original_label, source.human_label).reindex(index=[0, 1], columns=LABELS, fill_value=0)
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.imshow(table.to_numpy(), cmap='Blues', vmin=0, vmax=50, aspect='auto')
    ax.set_xticks(range(3), NAMES)
    ax.set_yticks([0, 1], ['Исходный код 0\nn = 50', 'Исходный код 1\nn = 50'])
    for row in range(2):
        for column in range(3):
            count = int(table.iloc[row, column])
            ax.text(column, row, f'{count}\n{count/50:.0%} строки', ha='center', va='center', color='white' if count > 25 else '#14385C', fontsize=23, weight='bold')
    ax.set(title='Исходные коды и ручные метки пилота', xlabel='Метка пользователя')
    save_figure('05_label_comparison.png')


def quality_summary(active, data, source):
    counts = [len(active), int((~data.missing_text).sum()), int((~data.missing_reason).sum()), int(data.translation_checked.str.lower().eq('да').sum()), len(source)]
    fig, ax = plt.subplots(figsize=(13, 6))
    labels = ['Уникальные ID', 'Заполнен русский текст', 'Есть основание решения', 'Подтверждён перевод', 'Оригинал сверен с train']
    bars = ax.barh(labels, counts, color=COLORS[0], height=.65)
    ax.bar_label(bars, labels=[f'{count}/100' for count in counts], padding=7, fontsize=18)
    ax.set(title='Полнота данных и прослеживаемость', xlim=(0, 118), xlabel='Число примеров')
    ax.invert_yaxis()
    ax.spines[['top', 'right']].set_visible(False)
    save_figure('06_completeness.png')
    groups = defaultdict(list)
    for row in source.to_dict('records'):
        groups[' '.join(row['translation'].lower().split())].append(row['id'])
    duplicates = [ids for ids in groups.values() if len(ids)>1]
    assert len(duplicates)==4
    (OUTPUT / 'duplicate_pairs.json').write_text(json.dumps(duplicates, ensure_ascii=False, indent=2), encoding='utf-8')


def chars_words(data):
    fig, ax = plt.subplots(figsize=(12, 6.5))
    for label, name, color in zip(LABELS, NAMES, COLORS):
        group = data[data.label == label]
        ax.scatter(group.chars, group.words, label=f'{name} (n = {len(group)})', color=color, s=75, alpha=.7, edgecolors='white')
    offsets = {'022': (15, 12), '037': (-25, -20), '088': (5, -16)}
    for _, row in data[data.chars > 254.375].iterrows():
        sample = row.id.rsplit('-', 1)[1]
        ax.annotate(sample, (row.chars, row.words), xytext=offsets.get(sample, (5, 6)), textcoords='offset points', fontsize=13)
    correlation = data[['chars', 'words']].corr().iloc[0, 1]
    ax.set(title=f'Число символов и слов: Pearson r = {correlation:.3f}', xlabel='Символы', ylabel='Слова (разделение по пробелам)')
    ax.legend(fontsize=13)
    ax.spines[['top', 'right']].set_visible(False)
    save_figure('07_chars_words.png')
    return float(correlation)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':16, 'axes.titlesize':22, 'axes.labelsize':17})
    active, data, source = load_data()
    write_statistics(data)
    length_histogram(data)
    length_boxplots(data)
    question_marks(data)
    semantic_characteristics(data)
    source_labels(source)
    quality_summary(active, data, source)
    correlation = chars_words(data)
    summary = {'n':len(data), 'labels':data.label.value_counts().to_dict(), 'chars_words_pearson':correlation, 'figures':7, 'duplicate_translation_pairs':4, 'note':'Descriptive pilot analysis; no causal interpretation or model metrics.'}
    (OUTPUT/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
