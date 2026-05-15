# Composite Materials ML Project

Рабочий проект для аттестационного задания ВКР: прогнозирование конечных свойств композиционных материалов.

## Что реализовано

- очистка исходных Excel-таблиц `X_bp.xlsx` и `X_nup.xlsx`;
- удаление невалидных строк: нечисловые/пустые значения, физически невозможные значения, дубликаты индекса, строки без пары для INNER-объединения;
- объединение таблиц по `index` через `INNER JOIN`;
- обучение модели scikit-learn для прогноза:
  - модуля упругости при растяжении, ГПа;
  - прочности при растяжении, МПа;
- обучение нейронной сети `MLPRegressor` для рекомендации соотношения матрица-наполнитель;
- CLI-приложение `app.py`;
- веб-приложение `web_app.py` на Streamlit;
- сохранение моделей, метрик, схемы признаков и отчётов.

## Структура

```text
composite_materials_ml_project/
├── app.py
├── web_app.py
├── train.py
├── requirements.txt
├── data/
│   ├── raw/
│   │   ├── X_bp.xlsx
│   │   └── X_nup.xlsx
│   └── processed/
│       ├── X_bp.xlsx
│       ├── X_nup.xlsx
│       ├── X_bp_cleaned.xlsx
│       └── X_nup_cleaned.xlsx
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── metrics.py
│   ├── modeling.py
│   └── predictor.py
├── artifacts/
│   ├── property_model.joblib
│   ├── ratio_nn_model.joblib
│   ├── feature_schema.json
│   ├── metrics.json
│   ├── merged_dataset.csv
│   ├── sample_properties_input.json
│   └── sample_ratio_input.json
├── reports/
│   ├── cleaning_report.json
│   └── training_summary.json
└── docs/
    ├── technical_notes.md
    └── explanatory_note.docx
```

## Установка

```bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# Windows CMD
.venv\Scripts\activate.bat

# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
```

## Переобучение моделей

```bash
python train.py
```

После запуска обновятся файлы в `artifacts/`.

## CLI-прогноз свойств

```bash
python app.py --mode properties --input artifacts/sample_properties_input.json
```

## CLI-рекомендация соотношения

```bash
python app.py --mode ratio --input artifacts/sample_ratio_input.json
```

## Интерактивный CLI-режим

```bash
python app.py --mode properties
python app.py --mode ratio
```

## Web-приложение

```bash
streamlit run web_app.py
```

## Важное замечание по метрикам

Метрики сохранены в `artifacts/metrics.json`. Если R2 около нуля или ниже нуля, это означает слабую статистическую связь на данных, а не ошибку запуска. Для ВКР честнее показать реальный результат, чем притворяться, что дерево решений внезапно стало оракулом материаловедения.
