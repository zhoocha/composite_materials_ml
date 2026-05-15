from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.predictor import CompositeMaterialPredictor


ARTIFACTS_DIR = Path("artifacts")

st.set_page_config(
    page_title="Composite Materials ML",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background:
            radial-gradient(circle at top left, rgba(37, 99, 235, 0.16), transparent 32rem),
            radial-gradient(circle at top right, rgba(20, 184, 166, 0.14), transparent 28rem),
            linear-gradient(180deg, #f8fafc 0%, #eef2ff 100%);
    }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    .block-container {
        padding-top: 2.2rem;
        padding-bottom: 3rem;
        max-width: 1280px;
    }
    .hero {
        padding: 2rem 2rem 1.7rem 2rem;
        border-radius: 28px;
        border: 1px solid rgba(37, 99, 235, 0.14);
        background: linear-gradient(135deg, rgba(255,255,255,0.94), rgba(239,246,255,0.90));
        box-shadow: 0 24px 70px rgba(30, 41, 59, 0.10);
        margin-bottom: 1.2rem;
    }
    .hero-title {
        font-size: 2.25rem;
        line-height: 1.1;
        font-weight: 850;
        letter-spacing: -0.045em;
        color: #0f172a;
        margin: 0 0 0.7rem 0;
    }
    .hero-subtitle {
        color: #64748b;
        font-size: 1.05rem;
        line-height: 1.65;
        max-width: 920px;
        margin: 0;
    }
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.55rem;
        margin-top: 1.15rem;
    }
    .pill {
        display: inline-flex;
        padding: 0.45rem 0.72rem;
        border-radius: 999px;
        background: rgba(37, 99, 235, 0.09);
        color: #1e40af;
        font-size: 0.86rem;
        font-weight: 650;
        border: 1px solid rgba(37, 99, 235, 0.13);
    }
    .section-card {
        padding: 1.25rem;
        border-radius: 24px;
        background: rgba(255, 255, 255, 0.86);
        border: 1px solid rgba(15, 23, 42, 0.08);
        box-shadow: 0 18px 55px rgba(15, 23, 42, 0.08);
        margin-bottom: 1rem;
    }
    .card-title {
        font-size: 1.15rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin-bottom: 0.35rem;
        color: #0f172a;
    }
    .card-subtitle {
        color: #64748b;
        font-size: 0.92rem;
        line-height: 1.55;
        margin-bottom: 0.8rem;
    }
    .result-card {
        padding: 1.2rem;
        border-radius: 22px;
        background: linear-gradient(135deg, rgba(37, 99, 235, 0.10), rgba(20, 184, 166, 0.10));
        border: 1px solid rgba(37, 99, 235, 0.16);
        margin-top: 0.8rem;
    }
    .result-label {
        color: #64748b;
        font-size: 0.85rem;
        margin-bottom: 0.2rem;
    }
    .result-value {
        font-size: 1.65rem;
        font-weight: 850;
        color: #0f172a;
        letter-spacing: -0.03em;
        margin-bottom: 0.8rem;
    }
    .hint {
        padding: 0.9rem 1rem;
        border-radius: 18px;
        background: rgba(245, 158, 11, 0.10);
        border: 1px solid rgba(245, 158, 11, 0.18);
        color: #92400e;
        font-size: 0.92rem;
        line-height: 1.55;
    }
    .success-note {
        padding: 0.9rem 1rem;
        border-radius: 18px;
        background: rgba(22, 163, 74, 0.10);
        border: 1px solid rgba(22, 163, 74, 0.16);
        color: #166534;
        font-size: 0.92rem;
        line-height: 1.55;
    }
    div[data-testid="stMetric"] {
        background: rgba(255,255,255,0.72);
        border: 1px solid rgba(15,23,42,0.08);
        border-radius: 18px;
        padding: 0.8rem 1rem;
        box-shadow: 0 10px 30px rgba(15, 23, 42, 0.05);
    }
    .stButton > button {
        width: 100%;
        border-radius: 16px;
        padding: 0.75rem 1rem;
        font-weight: 800;
        border: 0;
        background: linear-gradient(135deg, #2563eb 0%, #14b8a6 100%);
        color: white;
        box-shadow: 0 14px 34px rgba(37, 99, 235, 0.22);
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 18px 42px rgba(37, 99, 235, 0.26);
        color: white;
    }
    button[data-baseweb="tab"] {
        border-radius: 999px;
        padding: 0.25rem 1rem;
        background: rgba(255,255,255,0.65);
        border: 1px solid rgba(15,23,42,0.08);
    }
    section[data-testid="stSidebar"] {
        background: rgba(248, 250, 252, 0.94);
        border-right: 1px solid rgba(15, 23, 42, 0.08);
    }
</style>
"""


def inject_css() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource
def load_predictor() -> CompositeMaterialPredictor:
    return CompositeMaterialPredictor(ARTIFACTS_DIR)


@st.cache_data
def load_json_file(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def safe_load_json(path: Path, default: dict[str, Any] | None = None) -> dict[str, Any]:
    try:
        return load_json_file(str(path))
    except FileNotFoundError:
        return default or {}


def fmt_number(value: float, digits: int = 4) -> str:
    value = float(value)
    if abs(value) >= 100:
        return f"{value:,.2f}".replace(",", " ")
    return f"{value:.{digits}f}"


def render_hero() -> None:
    st.markdown(
        """
        <div class="hero">
            <div class="hero-title">Прогнозирование свойств композиционных материалов</div>
            <p class="hero-subtitle">
                Локальное ML-приложение для расчёта модуля упругости, прочности при растяжении
                и рекомендации соотношения матрица-наполнитель на основе очищенного датасета.
            </p>
            <div class="pill-row">
                <span class="pill">🧪 Composite Materials</span>
                <span class="pill">⚙️ scikit-learn</span>
                <span class="pill">🧠 MLPRegressor</span>
                <span class="pill">📊 Streamlit UI</span>
                <span class="pill">💾 joblib models</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(metrics: dict[str, Any], schema: dict[str, Any]) -> None:
    st.sidebar.markdown("## 🧪 Composite ML")
    st.sidebar.markdown("Приложение работает локально и использует модели из папки `artifacts`.")
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Данные")

    dataset = metrics.get("dataset", {})
    rows = dataset.get("rows") or schema.get("rows_after_inner_merge") or "—"
    columns = dataset.get("columns") or schema.get("columns_after_inner_merge") or "—"

    st.sidebar.metric("Строк после очистки", rows)
    st.sidebar.metric("Столбцов", columns)

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Лучшая модель")
    st.sidebar.success(str(metrics.get("best_property_model", "—")))
    st.sidebar.markdown("---")
    st.sidebar.caption("Если качество низкое, причина обычно в малом числе валидных строк после очистки данных.")


def input_form(features: list[str], sample: dict[str, Any], prefix: str) -> dict[str, float]:
    payload: dict[str, float] = {}
    cols = st.columns(2)
    for idx, feature in enumerate(features):
        with cols[idx % 2]:
            default = float(sample.get(feature, 0.0))
            payload[feature] = st.number_input(
                feature,
                value=default,
                format="%.6f",
                key=f"{prefix}_{feature}",
            )
    return payload


def result_block(result: dict[str, float], units: dict[str, str] | None = None) -> None:
    units = units or {}
    st.markdown('<div class="result-card">', unsafe_allow_html=True)
    for name, value in result.items():
        unit = units.get(name, "")
        st.markdown(
            f"""
            <div class="result-label">{name}</div>
            <div class="result-value">{fmt_number(value)} {unit}</div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)


def metrics_to_dataframe(metrics: dict[str, Any]) -> pd.DataFrame:
    candidates = metrics.get("property_model_candidates", {})
    rows: list[dict[str, Any]] = []
    for model_name, model_metrics in candidates.items():
        row = {"model": model_name}
        for key, value in model_metrics.items():
            if isinstance(value, (int, float)):
                row[key] = value
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    preferred_cols = ["model", "r2_avg", "mae_avg", "mse_avg", "rmse_avg", "mape_avg_percent"]
    ordered = [c for c in preferred_cols if c in df.columns]
    other = [c for c in df.columns if c not in ordered]
    return df[ordered + other]


def render_properties_tab(predictor: CompositeMaterialPredictor) -> None:
    sample = safe_load_json(ARTIFACTS_DIR / "sample_properties_input.json")
    features = predictor.schema["property_features"]
    left, right = st.columns([1.35, 0.85], gap="large")

    with left:
        st.markdown(
            """
            <div class="section-card">
                <div class="card-title">Входные параметры материала</div>
                <div class="card-subtitle">Заполни значения признаков. По умолчанию подставлен пример из обучающего датасета.</div>
            """,
            unsafe_allow_html=True,
        )
        with st.form("properties_form"):
            payload = input_form(features, sample, "props")
            submitted = st.form_submit_button("Рассчитать модуль и прочность")
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown(
            """
            <div class="section-card">
                <div class="card-title">Результат прогноза</div>
                <div class="card-subtitle">Модель возвращает два конечных свойства композиционного материала.</div>
            """,
            unsafe_allow_html=True,
        )
        if submitted:
            try:
                result = predictor.predict_properties(payload)
                units = {
                    "Модуль упругости при растяжении, ГПа": "ГПа",
                    "Прочность при растяжении, МПа": "МПа",
                }
                result_block(result, units)
            except Exception as exc:
                st.error(f"Не удалось выполнить прогноз: {exc}")
        else:
            st.markdown(
                """
                <div class="hint">Нажми кнопку расчёта после проверки входных параметров. Прогноз появится в этом блоке.</div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)


def render_ratio_tab(predictor: CompositeMaterialPredictor) -> None:
    sample = safe_load_json(ARTIFACTS_DIR / "sample_ratio_input.json")
    features = predictor.schema["ratio_features"]
    left, right = st.columns([1.35, 0.85], gap="large")

    with left:
        st.markdown(
            """
            <div class="section-card">
                <div class="card-title">Параметры для рекомендации соотношения</div>
                <div class="card-subtitle">Нейронная сеть оценивает рекомендуемое значение «Соотношение матрица-наполнитель».</div>
            """,
            unsafe_allow_html=True,
        )
        with st.form("ratio_form"):
            payload = input_form(features, sample, "ratio")
            submitted = st.form_submit_button("Рекомендовать соотношение")
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown(
            """
            <div class="section-card">
                <div class="card-title">Рекомендация нейронной сети</div>
                <div class="card-subtitle">Расчёт выполняется моделью MLPRegressor, сохранённой в artifacts.</div>
            """,
            unsafe_allow_html=True,
        )
        if submitted:
            try:
                result = predictor.recommend_ratio(payload)
                result_block(result)
            except Exception as exc:
                st.error(f"Не удалось выполнить рекомендацию: {exc}")
        else:
            st.markdown(
                """
                <div class="hint">Укажи параметры материала и нажми кнопку. Рекомендованное соотношение появится здесь.</div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)


def render_metrics_tab(metrics: dict[str, Any]) -> None:
    st.markdown(
        """
        <div class="section-card">
            <div class="card-title">Метрики качества моделей</div>
            <div class="card-subtitle">Для задачи регрессии используются MAE, MSE, RMSE, R² и MAPE. Низкий R² на малом датасете не является ошибкой запуска.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Лучшая модель свойств", str(metrics.get("best_property_model", "—")))
    col2.metric("Строк в датасете", metrics.get("dataset", {}).get("rows", "—"))
    col3.metric("Признаков для свойств", metrics.get("dataset", {}).get("property_features_count", "—"))

    df = metrics_to_dataframe(metrics)
    if not df.empty:
        st.markdown("### Сравнение моделей для свойств")
        st.dataframe(df, use_container_width=True, hide_index=True)

    ratio_metrics = metrics.get("ratio_neural_network", {})
    if ratio_metrics:
        st.markdown("### Метрики нейронной сети для соотношения")
        ratio_df = pd.DataFrame([{"metric": key, "value": value} for key, value in ratio_metrics.items()])
        st.dataframe(ratio_df, use_container_width=True, hide_index=True)

    note = metrics.get("note")
    if note:
        st.markdown(f'<div class="hint"><b>Интерпретация:</b> {note}</div>', unsafe_allow_html=True)


def render_about_tab() -> None:
    st.markdown(
        """
        <div class="section-card">
            <div class="card-title">Как пользоваться приложением</div>
            <div class="card-subtitle">Приложение демонстрирует полный ML-пайплайн: очистка данных, обучение моделей, сохранение артефактов и выдача прогноза.</div>
            <div class="success-note">
                <b>1.</b> Вкладка «Прогноз свойств» — расчёт модуля и прочности.<br>
                <b>2.</b> Вкладка «Соотношение» — рекомендация матрица-наполнитель.<br>
                <b>3.</b> Вкладка «Метрики» — качество моделей и ограничения датасета.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("### Файлы, которые использует приложение")
    st.code(
        """artifacts/
├── property_model.joblib
├── ratio_nn_model.joblib
├── feature_schema.json
├── metrics.json
├── sample_properties_input.json
└── sample_ratio_input.json""",
        language="text",
    )


def main() -> None:
    inject_css()
    render_hero()

    required_files = [
        ARTIFACTS_DIR / "property_model.joblib",
        ARTIFACTS_DIR / "ratio_nn_model.joblib",
        ARTIFACTS_DIR / "feature_schema.json",
        ARTIFACTS_DIR / "metrics.json",
    ]
    missing = [str(path) for path in required_files if not path.exists()]
    if missing:
        st.error("Не найдены артефакты модели. Сначала запусти `python train.py`.")
        st.code("\n".join(missing), language="text")
        return

    predictor = load_predictor()
    metrics = safe_load_json(ARTIFACTS_DIR / "metrics.json")
    render_sidebar(metrics, predictor.schema)

    props_tab, ratio_tab, metrics_tab, about_tab = st.tabs([
        "📈 Прогноз свойств",
        "🧠 Соотношение",
        "📊 Метрики",
        "ℹ️ О проекте",
    ])
    with props_tab:
        render_properties_tab(predictor)
    with ratio_tab:
        render_ratio_tab(predictor)
    with metrics_tab:
        render_metrics_tab(metrics)
    with about_tab:
        render_about_tab()


if __name__ == "__main__":
    main()