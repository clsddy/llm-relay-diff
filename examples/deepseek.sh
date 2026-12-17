#!/usr/bin/env bash
# 官方 DeepSeek vs 中转站示例
# 先设置环境变量（不要把真实 key 写进本文件）
#   export OFFICIAL_API_KEY="sk-官方key"
#   export RELAY_API_KEY="sk-中转key"
set -euo pipefail

python -m relaydiff run \
  --preset deepseek \
  --relay-url "https://your-relay.example.com/v1" \
  --relay-model "deepseek-v4.1-flash-1214" \
  --suite standard \
  --trials 6 \
  --output report.md \
  --json report.json
