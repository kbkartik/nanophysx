#!/usr/bin/env bash

set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"

cmake -S . -B build
cmake --build build --target nanophysics_test_mixed_contact
./build/nanophysics_test_mixed_contact
