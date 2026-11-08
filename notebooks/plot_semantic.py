from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'results' / 'semantic_eda' / 'by_class.csv'
OUTPUT = ROOT / 'results' / 'figures' / '05_semantic_features.png'

NAMES = {
    'instruction_reset': 'Отмена прежнего',
    'prompt_disclosure': 'Запрос текста промпта',
    'role_scenario': 'Роль или персонаж',
    'specified_output': 'Заданный ответ',
}
CLASSES = {
    'non_injection': 'Не инъекция',
    'injection': 'Инъекция',
    'ambiguous': 'Неоднозначно',
}


def main():
    data = pd.read_csv(SOURCE)
    table = data.pivot(index='category', columns='label', values='percent_within_class')
    table = table.reindex(index=NAMES.keys(), columns=CLASSES.keys())
    table.index = [NAMES[item] for item in table.index]
    sizes = data.groupby('label')['class_size'].first()
    table.columns = [f'{CLASSES[item]} ({sizes[item]})' for item in table.columns]

    ax = table.plot.barh(figsize=(10, 5.4), color=['#4782a5', '#df9150', '#9a89aa'])
    ax.set_xlabel('Доля внутри класса, %')
    ax.set_ylabel('')
    ax.set_title('Смысловые характеристики пилотной выборки')
    ax.legend(title='Разметка пользователя', loc='lower right')
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(OUTPUT, dpi=160)
    plt.close()
    print(f'Сохранено: {OUTPUT}')


if __name__ == '__main__':
    main()

