#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
output_dir="${1:-$project_dir/data/pickscore}"
revision="cbb14f84b8312b620390dfcbe2fab69c1383b104"
base_url="https://raw.githubusercontent.com/NVlabs/DiffusionNFT/$revision/dataset/pickscore"

mkdir -p "$output_dir"
for split in train test; do
  curl --fail --location --retry 3 \
    "$base_url/$split.txt" --output "$output_dir/$split.txt"
done

expected_train="2f425adcbb9a6d0feee7c6c448e1cb83a1f71deca9434b803907e2578eca837f"
expected_test="d75c025fa451866e70f7e36243f7cdd93095523cb51f5f9651f2ce3236d20262"
actual_train="$(sha256sum "$output_dir/train.txt" | awk '{print $1}')"
actual_test="$(sha256sum "$output_dir/test.txt" | awk '{print $1}')"
test "$actual_train" = "$expected_train"
test "$actual_test" = "$expected_test"

echo "Prepared PickScore prompts in $output_dir (25432 train, 2048 test)."
