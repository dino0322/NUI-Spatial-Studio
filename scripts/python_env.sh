#!/usr/bin/env bash
# Source after setting PROJECT_ROOT. Explicit override, active environment, local venv, PATH.
if [[ -z "${NUI_PYTHON:-}" ]]; then
  if [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
    NUI_PYTHON="$VIRTUAL_ENV/bin/python"
  elif [[ -n "${CONDA_PREFIX:-}" && -x "$CONDA_PREFIX/bin/python" ]]; then
    NUI_PYTHON="$CONDA_PREFIX/bin/python"
  elif [[ -x "$PROJECT_ROOT/.venv/bin/python" ]]; then
    NUI_PYTHON="$PROJECT_ROOT/.venv/bin/python"
  else
    NUI_PYTHON="$(command -v python3 || command -v python || true)"
  fi
fi
NUI_PYTHON="$(command -v "$NUI_PYTHON" || true)"
if [[ -z "$NUI_PYTHON" || ! -x "$NUI_PYTHON" ]]; then
  echo 'Python을 찾을 수 없습니다. README대로 환경을 설치·활성화하거나 NUI_PYTHON을 지정하세요.' >&2
  exit 1
fi
export NUI_PYTHON
