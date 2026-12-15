#!/usr/bin/env bash
# Parity test (python, always) + Kotlin contract tests.
# Compiles core (kotlin/) + extras (kotlin-extras/) + ContractTest together.
#
# Toolchain discovery, in order:
#   java:    PATH, $JAVA_HOME/bin/java, workspace toolchain JDK
#            (../toolchain/jdk-*/bin/java or ~/workspace/toolchain/jdk-*/bin/java;
#             this VM: ~/workspace/toolchain/jdk-17.0.21.1+2)
#   kotlinc: PATH, else Gradle's embedded compiler in the workspace toolchain
#            (../toolchain/gradle-*/lib/kotlin-compiler-embeddable-*.jar; its
#             runtime needs kotlin-stdlib + kotlin-reflect (same version) +
#             kotlinx-coroutines-core-jvm + annotations from the same lib dir)
# If neither route yields java + a Kotlin compiler, the Kotlin half is skipped.
set -u
cd "$(dirname "$0")/.."   # tiny-model/
python3 kotlin/tools/parity_test.py || exit 1

TOOLCHAIN_DIRS="../toolchain $HOME/workspace/toolchain"

JAVA=""
if command -v java >/dev/null 2>&1; then
  JAVA="$(command -v java)"
elif [ -n "${JAVA_HOME:-}" ] && [ -x "$JAVA_HOME/bin/java" ]; then
  JAVA="$JAVA_HOME/bin/java"
else
  for d in $TOOLCHAIN_DIRS; do
    for cand in "$d"/jdk-*/bin/java; do
      [ -x "$cand" ] && { JAVA="$cand"; break 2; }
    done
  done
fi

KOTLINC=""
COMPILER_JAR=""
STDLIB_JAR=""
COMPILER_CP=""
if command -v kotlinc >/dev/null 2>&1; then
  KOTLINC="$(command -v kotlinc)"
else
  for d in $TOOLCHAIN_DIRS; do
    for cand in "$d"/gradle-*/lib/kotlin-compiler-embeddable-*.jar; do
      [ -f "$cand" ] || continue
      ver="${cand##*kotlin-compiler-embeddable-}"; ver="${ver%.jar}"
      stdlib="$(dirname "$cand")/kotlin-stdlib-$ver.jar"
      if [ -f "$stdlib" ]; then
        COMPILER_JAR="$cand"; STDLIB_JAR="$stdlib"
        lib="$(dirname "$cand")"
        COMPILER_CP="$cand:$stdlib"
        # Compiler runtime deps shipped in Gradle's lib dir (glob: any version).
        for dep in "$lib/kotlin-reflect-$ver.jar" \
                   "$lib"/kotlinx-coroutines-core-jvm-*.jar \
                   "$lib"/annotations-*.jar; do
          [ -f "$dep" ] && COMPILER_CP="$COMPILER_CP:$dep"
        done
        break 2
      fi
    done
  done
fi

if [ -z "$JAVA" ] || { [ -z "$KOTLINC" ] && [ -z "$COMPILER_JAR" ]; }; then
  echo "SKIP Kotlin contract tests: no java + kotlinc on PATH and no workspace toolchain found."
  echo "Install a JDK + Kotlin compiler (or provide ~/workspace/toolchain) and re-run."
  exit 0
fi

SOURCES=(
  kotlin/src/main/kotlin/tinymodel/*.kt
  kotlin-extras/src/main/kotlin/dev/tinymodel/extras/*.kt
  kotlin/src/test/kotlin/tinymodel/ContractTest.kt
  kotlin/src/test/kotlin/tinymodel/TmdlV2ContractTest.kt
  kotlin/src/test/kotlin/tinymodel/AgenticContractTest.kt
  kotlin/src/test/kotlin/tinymodel/AgenticGoldens.kt
)

OUT_DIR="$(mktemp -d)"
FIXTURE_DIR="$(mktemp -d)"
trap 'rm -rf "$OUT_DIR" "$FIXTURE_DIR"' EXIT

# TMDL v2 parity fixtures: Python-encode the shipped v1 weights (all
# three encodings across the two models) into a temp dir -- never into
# assets/, shipped weights/defaults stay v1. ContractTest arg 2.
python3 tools/tmdl_v2.py encode kotlin/assets/model/personal_v5.bin \
  "$FIXTURE_DIR/personal_v5.tmdl2" >/dev/null || exit 1
python3 tools/tmdl_v2.py encode --encoding sparse-raw \
  kotlin/assets/model/personal_v5.bin \
  "$FIXTURE_DIR/personal_v5.sparse-raw.tmdl2" >/dev/null || exit 1
python3 tools/tmdl_v2.py encode kotlin/assets/model/store_v3.bin \
  "$FIXTURE_DIR/store_v3.tmdl2" >/dev/null || exit 1
python3 tools/tmdl_v2.py encode --encoding raw \
  kotlin/assets/model/store_v3.bin \
  "$FIXTURE_DIR/store_v3.raw.tmdl2" >/dev/null || exit 1

if [ -n "$KOTLINC" ]; then
  echo "Kotlin: $KOTLINC (java: $JAVA)"
  "$KOTLINC" "${SOURCES[@]}" -include-runtime -d "$OUT_DIR/contract.jar" || exit 1
  "$JAVA" -jar "$OUT_DIR/contract.jar" kotlin/assets/model "$FIXTURE_DIR" || exit 1
  "$JAVA" -cp "$OUT_DIR/contract.jar" tinymodel.AgenticContractTestKt || exit 1
else
  echo "Kotlin: $COMPILER_JAR (java: $JAVA)"
  "$JAVA" -cp "$COMPILER_CP" org.jetbrains.kotlin.cli.jvm.K2JVMCompiler \
    -cp "$STDLIB_JAR" -no-stdlib -no-reflect \
    -d "$OUT_DIR/classes" "${SOURCES[@]}" || exit 1
  "$JAVA" -cp "$OUT_DIR/classes:$STDLIB_JAR" \
    tinymodel.ContractTestKt kotlin/assets/model "$FIXTURE_DIR" || exit 1
  "$JAVA" -cp "$OUT_DIR/classes:$STDLIB_JAR" \
    tinymodel.AgenticContractTestKt || exit 1
fi
