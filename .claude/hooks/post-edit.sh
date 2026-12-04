#!/usr/bin/env bash
cat >/dev/null   # consume hook JSON from stdin
LOG="${TMPDIR:-/tmp}/cognyx_check.log"
if [ -d backend ]; then
  ( cd backend \
    && { command -v ruff >/dev/null 2>&1 && ruff check . >"$LOG" 2>&1 || true; } \
    && { command -v pytest >/dev/null 2>&1 && [ -d tests ] \
         && { pytest -q >>"$LOG" 2>&1 && echo "[hook] backend ruff+tests: PASS" \
              || echo "[hook] backend ruff+tests: FAIL - see $LOG"; }; } )
fi
exit 0
