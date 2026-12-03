#!/usr/bin/env bash
# Mutation testing: plant known bugs, one at a time, in a scratch copy of the
# kernels and check that the test suite catches each one.
# Usage: tests/mutation_test.sh   (run from anywhere; needs g++ with OpenMP)
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
FLAGS="-O2 -march=native -fopenmp"

caught=0; survived=0; n=0
printf "%-3s %-44s %-10s %s\n" "#" "planted bug" "result" "failing checks"
printf -- "-%.0s" {1..76}; echo

mutate() {  # name, file, exact old text, new text, expected (catch|equivalent)
    local name=$1 file=$2 old=$3 new=$4 expect=$5
    n=$((n + 1))
    rm -rf "$WORK/src"; cp -r "$ROOT/src" "$WORK/src"
    if ! python3 - "$WORK/src/$file" "$old" "$new" <<'EOF'
import sys
p, old, new = sys.argv[1:4]
s = open(p).read()
if s.count(old) != 1:
    sys.exit(1)
open(p, "w").write(s.replace(old, new))
EOF
    then printf "%-3s %-44s %s\n" "$n" "$name" "PATTERN NOT FOUND"; survived=$((survived + 1)); return; fi
    g++ $FLAGS -I"$ROOT/include" -I"$WORK/src" "$WORK/src/gemm.cpp" "$WORK/src/lora.cpp" \
        "$ROOT/tests/test_lora.cpp" -o "$WORK/t" 2> "$WORK/err" || { echo "build failed: $name"; cat "$WORK/err"; exit 1; }
    local fails; fails=$("$WORK/t" | grep -c '^FAIL')
    if [ "$fails" -gt 0 ]; then
        printf "%-3s %-44s %-10s %s\n" "$n" "$name" "CAUGHT" "$fails"; caught=$((caught + 1))
    elif [ "$expect" = equivalent ]; then
        printf "%-3s %-44s %-10s %s\n" "$n" "$name" "no effect" "0 (equivalent: value is discarded)"
    else
        printf "%-3s %-44s %-10s %s\n" "$n" "$name" "SURVIVED" "0"; survived=$((survived + 1))
    fi
}

mutate "bias skipped in micro-kernel" gemm.cpp \
"    if (bias) {
        V bb[NV];" \
"    if (false) {
        V bb[NV];" catch
mutate "scale (alpha) ignored when packing A" gemm.cpp \
"const float al = g.alpha;" "const float al = 1.f;" catch
mutate "k-block boundary off by one" gemm.cpp \
"const int64_t hi = std::min(p0 + kc, kt.off[s] + kt.t[s].k);" \
"const int64_t hi = std::min(p0 + kc, kt.off[s] + kt.t[s].k - 1);" catch
mutate "SIMD tail (n % W) dropped in dot path" simd.h \
"if (k < n) {
        const int rem" "if (false) {
        const int rem" catch
mutate "scale ignored in small-M axpy path" gemm.cpp \
"const V a = set1(g.alpha * arow[r][k]);" "const V a = set1(arow[r][k]);" catch
mutate "dB computed without scale" lora.cpp \
"const GemmTerm tdB{{dY, N, true}, {T, R, false}, M, scale};" \
"const GemmTerm tdB{{dY, N, true}, {T, R, false}, M, 1.f};" catch
mutate "multi-adapter uses adapter 0's B" lora.cpp \
"const float* Ba = B_stack + static_cast<int64_t>(a) * N * R;
                        float* y" \
"const float* Ba = B_stack;
                        float* y" catch
mutate "edge tile copies one column too few" gemm.cpp \
"        for (int j = 0; j < cols; ++j) C[i * ldc + j] = tmp[i * NR + j];" \
"        for (int j = 0; j < cols - 1; ++j) C[i * ldc + j] = tmp[i * NR + j];" catch
mutate "B panel padded with 1.0 instead of 0.0" gemm.cpp \
"for (; j < NR; ++j) dd[j] = 0.f;" "for (; j < NR; ++j) dd[j] = 1.f;" equivalent

printf -- "-%.0s" {1..76}; echo
echo "$caught of $n planted bugs caught; $survived real bug(s) missed"
[ "$survived" -eq 0 ]
