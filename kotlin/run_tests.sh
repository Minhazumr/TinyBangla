#!/usr/bin/env bash
# Parity test (python, always) + Kotlin contract tests (needs kotlinc+java).
set -u
cd "$(dirname "$0")/.."   # tiny-model/
python3 kotlin/tools/parity_test.py || exit 1
if command -v kotlinc >/dev/null 2>&1 && command -v java >/dev/null 2>&1; then
  OUT="$(mktemp -d)/contract.jar"
  kotlinc kotlin/src/main/kotlin/tinymodel/*.kt \
          kotlin/src/test/kotlin/tinymodel/ContractTest.kt \
          -include-runtime -d "$OUT" || exit 1
  java -jar "$OUT" kotlin/assets/model || exit 1
else
  echo "SKIP Kotlin contract tests: kotlinc/java not found on this machine."
  echo "Install a JDK + Kotlin compiler and re-run to execute ContractTest."
fi
