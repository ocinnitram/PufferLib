#!/usr/bin/env bash
# Regenerate the ground-truth fixtures, build the standalone dynamics test, run.
# No raylib / pufferlib needed — raylib.h here is a local stub and we do NOT add
# the real raylib include path, so the stub wins.
set -e
cd "$(dirname "$0")"

echo "[1/3] generating fixtures.h from thesis reference..."
python3 reference.py

echo "[2/3] compiling test_dynamics..."
cc -std=gnu11 -O2 -g -Wall -Wextra -Wno-unused -Wno-sign-compare \
   -I. -I.. \
   test_dynamics.c -lm -o test_dynamics

echo "[3/3] running..."
echo
./test_dynamics
