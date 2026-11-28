#!/bin/bash

# Check for required argument
if [ -z "$1" ]; then
    echo "Usage: $0 <json_dir>"
    echo "  json_dir: Directory containing the JSON files"
    exit 1
fi

# Directory containing the JSON files
JSON_DIR="$1"
OUTPUT_BASE="outputs"

# Collect all JSON files
json_files=("$JSON_DIR"/*.json)

echo "=========================================="
echo "Processing ${#json_files[@]} JSON files from: $JSON_DIR"
echo "Output directory: $OUTPUT_BASE"
echo "=========================================="

torchrun --nproc_per_node=8 --master_port=12341 \
    examples/inference.py \
    -i "${json_files[@]}" \
    -o "$OUTPUT_BASE" \
    --disable_guardrails \
    --num-steps 32 \
    --enable-parallel-tokenizer

if [ $? -eq 0 ]; then
    echo "Successfully processed all files!"
else
    echo "Error during batch inference"
    exit 1
fi
