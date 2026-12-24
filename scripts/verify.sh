#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "=== Gate 1: Read-Only Manifest SHA-256 Verification ==="
python3 scripts/fetch_data.py --verify --require-receipts

echo "=== Gate 2: Rebuild Raw ARM64+NEON Mach-O & Both Matched C Baselines ==="
PYTHONPATH="$ROOT" python3 silicon/build_smile.py
clang -O3 -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -Werror baselines/c/smile_c.c -o baselines/c/smile_c -lm
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/smile_c_simd.c -o baselines/c/smile_c_simd -lm

echo "=== Gate 3: Binary Hygiene (<= 64 KiB, nm -u empty, codesign -vvv, otool scan) ==="
SIZE=$(stat -f%z dist/smile_arm64)
echo "dist/smile_arm64 size: ${SIZE} bytes"
test "$SIZE" -le 65536
codesign -vvv dist/smile_arm64
NM_OUT=$(nm -u dist/smile_arm64 2>/dev/null)
test -z "$NM_OUT"
NEON_COUNT=$(otool -tvj dist/smile_arm64 | grep -c '\.2d\|\.16b' || true)
echo "NEON SIMD instruction count: ${NEON_COUNT}"
test "$NEON_COUNT" -ge 1000
MOV_SP=$(otool -tvj dist/smile_arm64 | grep -cE '(^|[[:space:]])mov[[:space:]]+x[0-9]+,[[:space:]]*sp($|[[:space:]])' || true)
ANY_XZR=$(otool -tvj dist/smile_arm64 | grep -cE '(^|[^a-zA-Z0-9_])[xw]zr([^a-zA-Z0-9_]|$)' || true)
ANY_X18=$(otool -tvj dist/smile_arm64 | grep -cE '(^|[^a-zA-Z0-9_])[xw]18([^a-zA-Z0-9_]|$)' || true)
BAD_SP=$(otool -tvj dist/smile_arm64 | grep -E '(^|[^a-zA-Z0-9_])sp([^a-zA-Z0-9_]|$)' | grep -cvE '(add|sub)[[:space:]]+sp,[[:space:]]*sp,[[:space:]]*#|\[sp(,|\])|add[[:space:]]+x[0-9]+,[[:space:]]*sp,[[:space:]]*#' || true)
BAD_LONG=$(otool -tvj dist/smile_arm64 | grep -c $'\t\.long\t' || true)
echo "Disasm audit: mov x*,sp=${MOV_SP}, xzr/wzr=${ANY_XZR}, x18/w18=${ANY_X18}, bad_sp=${BAD_SP}, .long=${BAD_LONG}"
test "$MOV_SP" -eq 0
test "$ANY_XZR" -eq 0
test "$ANY_X18" -eq 0
test "$BAD_SP" -eq 0
test "$BAD_LONG" -eq 0

echo "=== Gate 3b: Verify Rebuilt Binary SHA-256 Hashes Match data/benchmark_results.json 1:1 ==="
python3 - <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path(".")
bench = json.loads((root / "data" / "benchmark_results.json").read_text(encoding="utf-8"))
for key in ("arm64", "neon_c", "scalar_c"):
    e = bench["binaries"][key]
    p = root / e["path"]
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    if sha != e["sha256"]:
        print(f"ERROR: {key} ({e['path']}) SHA-256 mismatch: disk={sha} vs receipt={e['sha256']}", file=sys.stderr)
        sys.exit(1)
    print(f"  {key:8s} ({e['path']}): {p.stat().st_size:,} B sha256={sha[:16]}... MATCH")
PY

echo "=== Gate 4: Full Parity (QuantLib + SciPy + 50-Digit mpmath), ULP & Hardening Pytest Suite ==="
PYTHONPATH="$ROOT" uv run --with pytest --with numpy --with pandas --with scipy --with mpmath --with QuantLib pytest -v tests/

echo "=== Gate 5: Static Lint (ruff) & Hygiene Check ==="
if command -v ruff >/dev/null 2>&1; then
    ruff check silicon/ scripts/ tests/
else
    uvx ruff check silicon/ scripts/ tests/
fi
if grep -rnE --exclude="verify.sh" --exclude-dir="__pycache__" '(@gmail\.com|dotfiles|/Users/|/home/|\bdulalm5\b|\bdulalm4\b|\bagentbox\b|\bmacmini\b|\bmm4\b)' \
    README.md silicon/ baselines/c/*.c baselines/c/*.h tests/ scripts/ 2>/dev/null; then
    echo "FAIL: private path, email, or machine name detected in tracked sources" >&2
    exit 1
fi

echo "=== Gate 6: Local-Only CI Guard (Zero Hosted GitHub Actions) ==="
test ! -d "$ROOT/.github/workflows"
test -z "$(find "$ROOT" -maxdepth 3 -path '*/.github/workflows/*' 2>/dev/null || true)"

echo "ALL 6 GATES PASSED!"
