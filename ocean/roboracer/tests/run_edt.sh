#!/usr/bin/env bash
# Regenerate the EDT fixtures from the baked blob, build the standalone EDT test,
# run it. Same pattern as run.sh: raylib.h here is a local stub and we do NOT add
# the real raylib include path, so the stub wins. No pufferlib needed.
set -e
cd "$(dirname "$0")"

echo "[1/3] generating fixtures_edt.h from baked blob..."
python3 reference_edt.py

echo "[2/3] compiling test_edt..."
cc -std=gnu11 -O2 -g -Wall -Wextra -Wno-unused -Wno-sign-compare \
   -I. -I.. \
   test_edt.c -lm -o test_edt

echo "[3/3] running..."
echo
./test_edt
