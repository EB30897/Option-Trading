#!/usr/bin/env bash
# Full verification: lint, strict types, unit + end-to-end CLI tests.
#
#   scripts/check.sh            # offline (what CI runs on every push)
#   scripts/check.sh --network  # also live FRED / SEC EDGAR integration tests
#   scripts/check.sh --all-pythons   # repeat the test suite on every python3.1x found
set -euo pipefail
cd "$(dirname "$0")/.."

NETWORK=0
ALL_PY=0
for arg in "$@"; do
  case "$arg" in
    --network) NETWORK=1 ;;
    --all-pythons) ALL_PY=1 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

PY="${PYTHON:-python3}"
export OPTIONS_COMMITTEE_OFFLINE=1

step() { printf '\n\033[1m== %s\033[0m\n' "$*"; }

step "ruff (unused / undefined names, syntax)"
"$PY" -m ruff check .

step "mypy --strict"
"$PY" -m mypy --exclude tests .

step "pytest (unit + CLI smoke)"
"$PY" -m pytest -q -p no:cacheprovider

if [[ $NETWORK == 1 ]]; then
  step "pytest -m network (live FRED + EDGAR)"
  RUN_NETWORK_TESTS=1 "$PY" -m pytest -q -p no:cacheprovider -m network
fi

if [[ $ALL_PY == 1 ]]; then
  for v in 3.11 3.12 3.13; do
    if command -v "python$v" >/dev/null; then
      step "mypy + pytest on python$v (fresh venv, declared requirements only)"
      tmp="$(mktemp -d)"
      "python$v" -m venv "$tmp/venv"
      "$tmp/venv/bin/pip" install -q -r requirements.txt pytest mypy
      # numpy's type stubs differ by version, and older Pythons resolve older numpy
      "$tmp/venv/bin/python" -m mypy --exclude tests .
      "$tmp/venv/bin/python" -m pytest -q -p no:cacheprovider
      rm -rf "$tmp"
    fi
  done
fi

step "all checks passed"
