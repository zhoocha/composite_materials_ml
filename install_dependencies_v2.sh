#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

echo "==> Проект: $PROJECT_DIR"

if ! command -v python3 >/dev/null 2>&1; then
  echo "ОШИБКА: python3 не найден. Установи Python 3."
  exit 1
fi

PY_VERSION="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
echo "==> Найден Python: $PY_VERSION"

install_venv_package() {
  echo "==> Пытаюсь установить пакет venv через apt..."
  if ! command -v apt >/dev/null 2>&1; then
    echo "ОШИБКА: apt не найден. Установи python${PY_VERSION}-venv вручную."
    exit 1
  fi

  sudo apt update
  sudo apt install -y "python${PY_VERSION}-venv" || sudo apt install -y python3-venv
}

test_venv_creation() {
  local tmp_dir
  tmp_dir="$(mktemp -d)"
  if python3 -m venv "$tmp_dir/test_venv" >/dev/null 2>&1 \
     && [ -x "$tmp_dir/test_venv/bin/python" ] \
     && "$tmp_dir/test_venv/bin/python" -m pip --version >/dev/null 2>&1; then
    rm -rf "$tmp_dir"
    return 0
  fi
  rm -rf "$tmp_dir"
  return 1
}

echo "==> Проверяю, умеет ли Python реально создавать venv..."
if ! test_venv_creation; then
  echo "==> venv установлен криво или отсутствует."
  install_venv_package
fi

echo "==> Удаляю старое окружение .venv..."
rm -rf .venv

echo "==> Создаю новое окружение .venv..."
if ! python3 -m venv .venv; then
  echo "==> Обычное создание не сработало. Пробую через --copies..."
  rm -rf .venv
  python3 -m venv --copies .venv
fi

if [ ! -x ".venv/bin/python" ]; then
  echo "ОШИБКА: .venv/bin/python не создан."
  echo "Попробуй вручную выполнить:"
  echo "  sudo apt install -y python${PY_VERSION}-venv python3-venv"
  echo "  rm -rf .venv"
  echo "  python3 -m venv --copies .venv"
  exit 1
fi

VENV_PY="$PROJECT_DIR/.venv/bin/python"

echo "==> Python внутри .venv:"
"$VENV_PY" --version
"$VENV_PY" -c 'import sys; print(sys.executable)'

echo "==> Обновляю pip/setuptools/wheel..."
PIP_CONFIG_FILE=/dev/null "$VENV_PY" -m pip install --upgrade pip setuptools wheel \
  --index-url https://pypi.org/simple \
  --trusted-host pypi.org \
  --trusted-host files.pythonhosted.org

echo "==> Устанавливаю совместимые зависимости..."
PIP_CONFIG_FILE=/dev/null "$VENV_PY" -m pip install \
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
"$VENV_PY" - <<'PY'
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
echo "Активируй окружение:"
echo "  source .venv/bin/activate"
echo
echo "Запуск проекта:"
echo "  python train.py"
echo "  python app.py --mode properties --input artifacts/sample_properties_input.json"
echo "  python app.py --mode ratio --input artifacts/sample_ratio_input.json"
echo "  streamlit run web_app.py"
