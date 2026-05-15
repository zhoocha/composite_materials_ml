from pathlib import Path

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"

BP_FILENAME = "X_bp.xlsx"
NUP_FILENAME = "X_nup.xlsx"
INDEX_COL = "index"

TARGET_PROPERTIES = [
    "Модуль упругости при растяжении, ГПа",
    "Прочность при растяжении, МПа",
]
TARGET_RATIO = "Соотношение матрица-наполнитель"

PHYSICAL_RULES_BP = {
    "Соотношение матрица-наполнитель": (0, None, False, False),
    "Плотность, кг/м3": (0, None, False, False),
    "модуль упругости, ГПа": (0, None, False, False),
    "Количество отвердителя, м.%": (0, None, False, False),
    "Содержание эпоксидных групп,%_2": (0, 100, False, True),
    "Температура вспышки, С_2": (0, None, False, False),
    "Поверхностная плотность, г/м2": (0, None, False, False),
    "Модуль упругости при растяжении, ГПа": (0, None, False, False),
    "Прочность при растяжении, МПа": (0, None, False, False),
    "Потребление смолы, г/м2": (0, None, False, False),
}

PHYSICAL_RULES_NUP = {
    "Угол нашивки, град": (0, 90, True, True),
    "Шаг нашивки": (0, None, False, False),
    "Плотность нашивки": (0, None, False, False),
}
