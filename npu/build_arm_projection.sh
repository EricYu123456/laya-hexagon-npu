#!/usr/bin/env bash
# KLEIDIAI points to a local Arm KleidiAI checkout. Use CC for cross compilation.
set -eu
: "${KLEIDIAI:?Set KLEIDIAI to a checkout of Arm KleidiAI}"
dir=$(cd "$(dirname "$0")" && pwd)
KLEIDIAI=$(cd "$KLEIDIAI" && pwd)
revision=22b017192033ee1d2189935b01c678fa3d7faa4d
test "$(git -C "$KLEIDIAI" rev-parse HEAD)" = "$revision" || {
    echo "Use KleidiAI commit $revision" >&2
    exit 1
}
src="$KLEIDIAI/kai/ukernels/matmul/matmul_clamp_f16_f16_f16p"
kernel="$src/kai_matmul_clamp_f16_f16_f16p32x1b_6x32_neon_mla"
tmp=$(mktemp "$dir/.arm-projection-XXXXXXXX")
trap 'rm -f -- "$tmp"' EXIT
"${CC:-cc}" -O3 -fPIC -shared -fopenmp -march=armv8.2-a+fp16 -I"$KLEIDIAI" \
    -ffile-prefix-map="$KLEIDIAI"=kleidiai -ffile-prefix-map="$dir"=npu \
    "$dir/arm_projection.c" "$kernel.c" "${kernel}_asm.S" -Wl,-z,defs -s -o "$tmp"
chmod 755 "$tmp"
mv "$tmp" "$dir/liblaya_arm_projection.so"
sha256sum "$dir/liblaya_arm_projection.so"
