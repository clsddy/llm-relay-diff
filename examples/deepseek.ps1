# PowerShell 示例：官方 DeepSeek vs 中转站
# 先设置环境变量（不要把真实 key 写进本文件）
#   $env:OFFICIAL_API_KEY = "sk-官方key"
#   $env:RELAY_API_KEY = "sk-中转key"

python -m relaydiff run `
  --preset deepseek `
  --relay-url "https://your-relay.example.com/v1" `
  --relay-model "deepseek-v4.1-flash-1214" `
  --suite standard `
  --trials 6 `
  --output report.md `
  --json report.json
