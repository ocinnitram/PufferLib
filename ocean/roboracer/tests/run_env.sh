#!/usr/bin/env bash
# Build + run the env-behaviour gate (rung 2): raytrace, reward, collision,
# progress, observation, action clamps. Uses the baked track blob directly
# (EDT_BLOB_PATH from fixtures_edt.h) — no python regen needed. raylib stubbed
# locally; the real raylib include path is deliberately omitted.
set -e
cd "$(dirname "$0")"

echo "[1/2] compiling test_env..."
cc -std=gnu11 -O2 -g -Wall -Wextra -Wno-unused -Wno-sign-compare \
   -I. -I.. \
   test_env.c -lm -o test_env

echo "[2/2] running..."
echo
./test_env
