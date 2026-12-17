# LLM Relay Diff

用**官方 API 当基线**，给中转站做同参数行为差分：同一组请求同时发给官方端和中转端，比较响应、Token 统计、工具调用、流式行为和长上下文检索。

它解决的是这个问题：

> 中转站宣传的是 DeepSeek V4.1 Flash 1214，实际给的会不会是 1017、别的模型、或者加了隐藏提示词？

只依赖 Python 3.10+ 标准库，无第三方依赖。

网页版（GitHub Pages，纯静态，浏览器直接请求中转端点）：[https://clsddy.github.io/llm-relay-diff/](https://clsddy.github.io/llm-relay-diff/)

## 网页版

`web/` 是纯静态的前端，部署在 GitHub Pages 上，不需要服务器：

- 填写中转 `Base URL`、模型名、API Key，选择仓库里的官方基线，即可在浏览器里跑同样的探针并与基线逐项对比。
- Key 只保存在页面内存中，不写浏览器存储、不进报告、不上传；页面唯一的外部请求就是直接发给你填写的端点。
- 官方侧不再调用 API，而是回放 `baselines/` 里已录制的官方响应（请求指纹不一致时会明确报错）。
- 浏览器直连依赖端点的 CORS 配置：预检必须显式允许 `Authorization` 头（`Access-Control-Allow-Headers: *` 在浏览器里不覆盖 `Authorization`）。不允许时请用本地 CLI。
- 长上下文探针在网页里默认不勾选，勾选会发送约 3.2 万 tokens 的长文本。

本地预览：在仓库根目录运行 `python -m http.server`，打开 `http://localhost:8000/web/`。

网页版的 JS 逻辑（`web/js/probes.js`）与 Python 探针保持同步，`tests/web/` 会用仓库基线回放并和 Python 生成的报告逐项比对。

## 它和 Veridrop 有什么不同

| | Veridrop | LLM Relay Diff |
|---|---|---|
| 强项 | Claude `thinking_signature` 加密级验真 | 官方 API vs 中转的同参数行为差分 |
| 官方基线 | 项目自带 / 托管站维护 | 用你自己的官方 API 现场采集 |
| DeepSeek 版本区分 | 国产检测明确不能区分 flash / pro | 并行工具调用、Agent 链路、长上下文等行为探针 |
| 运行方式 | 托管站或自托管 | 纯本地 CLI，key 只在本机内存里 |
| 报告 | 公开可分享页面 | 本地 Markdown + JSON |

**建议：验证 Claude 中转站优先用 Veridrop 的签名检测；验证 DeepSeek / OpenAI 兼容协议、排查“换芯 / 加隐藏提示词 / 降级”，用这个工具。**

## 检测项

| 探针 | 权重 | 检查什么 | 能发现什么 |
|---|---:|---|---|
| `basic_parity` | 15 | 相同 `pong` 请求的 prompt_tokens、模型名、响应内容 | 基础协议不兼容、模型名造假、token 统计不一致 |
| `token_scaling` | 15 | 短英文 / 加长文本 / 中文 prompt 的 prompt_tokens 及增量 | 中转站偷偷注入 system prompt、换分词器/模板 |
| `structured_output` | 15 | JSON Schema（不支持时回退 `json_object`）输出是否合规且一致 | 结构化输出被降级、字段缺失 |
| `tool_calling` | 10 | 单工具调用的工具名、参数、finish_reason | 工具调用损坏、参数被改写 |
| `parallel_tool_calls` | 20 | 多次抽样中单轮返回 2 个并行工具调用的比例 | **Agent 能力降级**（例如新版模型被换成旧版/便宜模型） |
| `agent_loop` | 10 | “并行调用 → 消费工具结果 → 正确回答”的多轮链路 | 多轮工具调用、`reasoning_content` 处理有缺陷 |
| `stream_consistency` | 10 | 流式与非流式文本、结束原因、usage 是否一致 | 流式截断、usage 造假、`stream_options` 不支持 |
| `long_context` | 20 | needle-in-haystack，默认关闭、显式开启才跑 | 长上下文被截断、窗口缩水 |

套件：

- `quick`：`basic_parity`、`token_scaling`、`tool_calling`、`parallel_tool_calls`
- `standard`（默认）：上面 4 项 + `structured_output`、`agent_loop`、`stream_consistency`
- `full`：`standard` + `long_context`（默认 32000 tokens 一档，产生额外费用）

## 安装

```bash
git clone https://github.com/clsddy/llm-relay-diff.git
cd llm-relay-diff
python -m pip install -e .
```

或者不安装，直接在项目目录里用：

```bash
python -m relaydiff --help
```

## 快速开始：官方 DeepSeek vs 中转

**不要把 key 写在命令行参数里**，用环境变量或 key 文件：

```bash
export OFFICIAL_API_KEY="sk-官方key"
export RELAY_API_KEY="sk-中转key"

python -m relaydiff run \
  --preset deepseek \
  --relay-url "https://your-relay.example.com/v1" \
  --relay-model "deepseek-v4.1-flash-1214" \
  --suite standard \
  --trials 6 \
  --output report.md \
  --json report.json
```

`--preset deepseek` 会填好官方端：

- `official_url`：`https://api.deepseek.com/v1`
- `official_model`：`deepseek-flash`

也可以不用预设，显式指定两端：

```bash
python -m relaydiff run \
  --official-url "https://api.deepseek.com/v1" --official-model "deepseek-flash" \
  --relay-url "https://your-relay.example.com/v1" --relay-model "deepseek-v4.1-flash-1214"
```

PowerShell 示例见 `examples/deepseek.ps1`，bash 示例见 `examples/deepseek.sh`。

## 使用官方基线对比（推荐，省官方 token）

仓库里可以保存一份**官方 API 的基线文件**（JSON，已脱敏）。以后验证任何中转站时，只需要调用中转 API，不需要重复消耗官方 token：

```bash
# 只调用中转，与仓库中的官方基线对比
export RELAY_API_KEY="sk-中转key"

python -m relaydiff compare \
  --baseline baselines/deepseek-flash/standard-32k.json \
  --relay-url "https://tp-api.chinadatapay.com:8000/v1" \
  --relay-model "deepseek-v4.1-flash-1214" \
  --output report.md \
  --json report.json
```

基线文件只保存官方响应数据（状态、token 统计、文本/工具调用/流式结果和请求指纹），不保存请求正文，也不保存原始 key 或部分掩码，因此可以公开提交到仓库。对比时如果探针代码或提示词和录制时不一致，会报“请求指纹不匹配”并要求重新生成基线。`compare` 信任本地/仓库中的基线文件，合并前请先审阅基线的改动。

重新生成并上传官方基线（会消耗官方 token；32k 档约 3.2 万 prompt tokens）：

```bash
export OFFICIAL_API_KEY="sk-官方key"

python -m relaydiff baseline \
  --preset deepseek \
  --suite standard \
  --trials 6 \
  --long-context-tokens 32000 \
  --timeout 600

# 默认输出到 baselines/deepseek-flash/standard-32k.json
git add baselines/
git commit -m "chore: refresh official baseline"
git push
```

也可以不装本地环境，在 GitHub 仓库的 **Actions → refresh-baseline → Run workflow** 手动触发刷新；需要先在仓库 Settings → Secrets 里配置 `OFFICIAL_API_KEY`。工作流会用该 key 跑官方基线并把结果提交回仓库。

## 常用参数

```text
--suite quick|standard|full      探针套件（默认 standard）
--trials N                       并行工具调用抽样次数，1-50（默认 6）
--timeout 180                    单次请求超时秒数（长上下文探针也使用该超时，跑大窗口时请调大）
--retries 1                      429/5xx/网络错误重试次数（仅重试 408/409/425/429/500/502/503/504）
--allow-insecure-http            允许明文 http:// 发送 key（默认只允许 https，仅本机调试用）
--long-context-tokens 32000      开启长上下文探针，可写 32000,100000
--official-key-env NAME          官方 key 环境变量名（默认 OFFICIAL_API_KEY）
--relay-key-env NAME             中转 key 环境变量名（默认 RELAY_API_KEY）
--official-key-file PATH         从文件读取官方 key（优先于环境变量）
--relay-key-file PATH            从文件读取中转 key
--output report.md               写入 Markdown 报告
--json report.json               写入完整 JSON 证据
--fail-on-mismatch               结论为“行为不一致”或“存在退化项”时退出码为 2，方便 CI 使用
```

命令：

- `run`：实时调用官方和中转两端跑差分
- `baseline`：只调用官方 API，录制基线 JSON
- `compare`：只调用中转 API，与基线 JSON 对比（沿用基线里的 suite/trials/长上下文档位和 timeout，可用 `--timeout`/`--retries` 覆盖）

运行前可以列一下探针：

```bash
python -m relaydiff probes
```

## 输出示例

```text
LLM Relay Diff · 官方 vs 中转 (v0.1.0)
官方: https://api.deepseek.com/v1 | deepseek-flash | key: sk-…f6
中转: https://relay.example.com/v1 | deepseek-v4.1-flash-1214 | key: sk-…91
套件: standard | 并行抽样: 6 次 | 时间: 2026-12-17T07:23:20+00:00
结论: 与官方行为一致 | 一致率: 100% | 可比项: 7/7

[一致] 基础响应与 Token 对齐 (权重 15)
    - [OK  ] prompt_tokens 一致: 官方=36 | 中转=36
    - [OK  ] 响应内容均包含 pong: 官方=True | 中转=True

[一致] 并行工具调用 (权重 20)
    官方: 6/6 次单轮返回 2 个并行工具调用
    中转: 6/6 次单轮返回 2 个并行工具调用
    - [OK  ] 并行调用率不低于官方（容差 34%）: 官方=1.0 | 中转=1.0
```

结论含义：

| 结论 | 含义 |
|---|---|
| 与官方行为一致 | 所有可比探针均未发现差异 |
| 行为不一致 | 两端都通过，但关键指标（token 数、并行调用率等）有差异 |
| 存在退化项 | 官方通过，中转失败 |
| 证据不完整 | 有探针报错、官方基线本身未通过，或无法比较 |

## 安全

- key 只从环境变量或 key 文件读取，不落盘到报告里。
- 报告里的 key 只保留掩码（如 `sk-…f6`；短 key 一律显示为 `***`），生成报告前会把 key 原文从所有字段中替换掉。
- 默认只允许 `https://` 端点，避免 key 明文传输；明文 `http://` 必须显式加 `--allow-insecure-http`，只建议本机调试使用。
- 拒绝所有 HTTP 重定向，避免中转站用 302 把 `Authorization` 头带到其他域名。
- 终端和 Markdown 报告会去除模型输出里的 ANSI 转义序列和控制字符，防止不可信响应篡改终端显示或写剪贴板。
- 报告是本地文件；如果写到公开目录，请自行检查是否包含不想公开的域名信息。
- 不要用主 key 测不明中转站；建议单独分配、可随时轮换的 key。

## 已知局限

- 这是**行为级差分**，不是模型权重的密码学证明。中转站可以在探针请求上路由到真模型、真实用户请求走别的模型。
- 探针只覆盖当前模型在协议层和行为层的可见差异；同一厂商两个版本如果在这些探针上表现一致，本工具无法区分。
- 并行工具调用是方向性信号，适合发现明显的版本/能力退化，不是版本号的绝对证明。
- 长上下文探针的 token 数是按空白分词估算的近似值，实际以 API 返回的 `prompt_tokens` 为准；该探针遵循 `--timeout`，跑大窗口时请自行调大超时。
- 不同中转站可能对 `json_schema`、`stream_options` 支持不同：工具会对两端使用相同回退逻辑，并把模式记录在报告里。
- 结果受网络、限流、模型服务抖动影响；重要场景建议在不同时间分别运行。

## 开发与测试

```bash
python -m unittest discover -s tests -v
```

仓库附带 GitHub Actions（`.github/workflows/tests.yml`），在 Ubuntu 和 Windows 上、Python 3.10 / 3.11 / 3.12 跑单元测试，不访问外网。

## License

MIT
