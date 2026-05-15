#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

echo "==> Проект: $PROJECT_DIR"

if ! command -v python3 >/dev/null 2>&1; then
  echo "ОШИБКА: python3 не найден. Установи Python 3 и запусти скрипт снова."
  exit 1
fi

PY_VERSION="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
echo "==> Найден Python: $PY_VERSION"

echo "==> Проверяю поддержку venv..."
if ! python3 -m venv --help >/dev/null 2>&1; then
  echo "==> Модуль venv не установлен. Пытаюсь установить через apt..."
  if command -v apt >/dev/null 2>&1; then
    sudo apt update
    sudo apt install -y "python${PY_VERSION}-venv" || sudo apt install -y python3-venv
  else
    echo "ОШИБКА: apt не найден. Установи пакет python${PY_VERSION}-venv вручную."
    exit 1
  fi
fi

echo "==> Удаляю старое виртуальное окружение .venv, если оно было..."
rm -rf .venv

echo "==> Создаю новое виртуальное окружение..."
python3 -m venv .venv

echo "==> Активирую виртуальное окружение..."
# shellcheck disable=SC1091
source .venv/bin/activate

echo "==> Python внутри окружения:"
which python
python --version

echo "==> Обновляю pip/setuptools/wheel внутри .venv..."
PIP_CONFIG_FILE=/dev/null python -m pip install --upgrade pip setuptools wheel \
  --index-url https://pypi.org/simple \
  --trusted-host pypi.org \
  --trusted-host files.pythonhosted.org

echo "==> Устанавливаю совместимые зависимости проекта..."
PIP_CONFIG_FILE=/dev/null python -m pip install \
  "numpy==1.24.4" \
  "scipy==1.10.1" \
  "pandas==2.0.3" \
  "scikit-learn==1.2.2" \
  "joblib==1.3.2" \
  "openpyxl==3.1.2" \
  "streamlit==1.28.2" \
  --index-url https://pypi.org/simple \
  --trusted-host pypi.org \
  --trusted-host files.pythonhosted.org

echo "==> Проверяю импорты..."
python - <<'PY'
import sys
import numpy
import scipy
import pandas
import sklearn
import joblib
import openpyxl

print("Python:", sys.executable)
print("numpy:", numpy.__version__)
print("scipy:", scipy.__version__)
print("pandas:", pandas.__version__)
print("scikit-learn:", sklearn.__version__)
print("joblib:", joblib.__version__)
print("openpyxl:", openpyxl.__version__)
print("OK: зависимости установлены корректно")
PY

echo
echo "Готово."
echo "Теперь активируй окружение командой:"
echo "  source .venv/bin/activate"
echo
echo "Потом можно запускать:"
echo "  python train.py"
echo "  python app.py --mode properties --input artifacts/sample_properties_input.json"
echo "  python app.py --mode ratio --input artifacts/sample_ratio_input.json"
echo "  streamlit run web_app.py"
