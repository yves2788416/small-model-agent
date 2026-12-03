# small-model-agent

[![CI](https://github.com/yves2788416/small-model-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/yves2788416/small-model-agent/actions/workflows/ci.yml)

> **不训练模型，只改架构。** 把 7B 本地模型用出多步任务能力。

一个跑在本机 [Ollama](https://ollama.com/) 上的 Agent 实验平台：规划器把任务拆成子任务，
执行器逐个落地，中间用短期记忆、长期记忆和向量检索兜底，任务结束后让模型反思并把结论写回磁盘。
**全程不调用云端 API，数据不出本机。**

---

## 它想解决什么问题

7B 模型单独用，做多步任务时会暴露两个毛病：**拆不开**、**记不住**。

- 你让它"读完 README，写一份摘要到文件里"，它可能直接开始编摘要，忘了写文件；
- 同一类任务做了十遍，它每遍都从零开始，不会吸取上次的教训。

这个项目不改模型，改的是模型外面那一层：

| 问题 | 这层怎么做 |
|---|---|
| 拆不开 | 规划器先输出结构化子任务（JSON），执行器一次只做一件 |
| 记不住 | 短期记忆存当前会话，长期记忆把经验落盘，下一轮先检索出来当提示 |
| 乱说话 | 先检索本地知识库，把有出处的段落塞进上下文 |
| 乱动文件 | 文件工具跑在沙箱里，路径先 resolve 再判断 |

## 架构

```mermaid
flowchart TD
    U["用户任务"] --> R["检索器<br/>Retriever"]
    R --> M["长期记忆<br/>相似经验"]
    M --> P["规划器 TaskDecomposer<br/>把任务拆成 JSON 子任务"]
    P --> D{"解析成功？"}
    D -- 否 --> F1["降级：整个任务当一步<br/>plan.degraded = true"]
    D -- 是 --> E["执行器 ActionExecutor"]
    F1 --> E
    E --> T{"子任务指定了工具？"}
    T -- 是 --> S["ToolRegistry<br/>文件沙箱 / 知识库检索"]
    T -- 否 --> L["小模型自己决定怎么做"]
    S --> A["结果汇总"]
    L --> A
    A --> G["反思引擎<br/>提取经验教训"]
    G --> LM[("长期记忆 memories.json")]
```

一句话概括调用链：`检索 → 规划 → 执行（带重试）→ 汇总 → 反思`。

## 怎么验证它真的在跑

**不需要 Ollama、不需要 GPU、不需要网络。** 模型换成按剧本回话的 `ScriptedLLM`，
向量换成纯 Python 的哈希向量，存储换成内存后端：

```bash
pip install -e ".[dev]"

pytest -q                              # 44 passed
python -m smallagent info --offline    # 打印当前配置、工具、索引状态
python -m smallagent index --offline   # 把 knowledge_base/documents 索引进内存
```

CI 在 Python 3.10 和 3.12 上每次推送都跑这三步（见上方徽章）。

## 真正跑起来（需要 Ollama）

```bash
# 1. 装好 Ollama，拉模型（约 4.7GB）
ollama pull qwen2.5:7b
python scripts/setup_ollama.py

# 2. 建索引
python -m smallagent index

# 3. 跑一个多步任务
python -m smallagent run "读一下 knowledge_base/documents 里的说明，把核心要点写进 workspace/summary.md"
```

其他入口：

```bash
python -m smallagent chat        # 交互对话（带 RAG 和记忆）
python -m smallagent info        # 自检：后端、工具、索引条数
```

想用云端更强的模型做规划？改 `config/config.yaml` 里的 `models.planner`：

```yaml
planner:
  provider: deepseek
  model: deepseek-chat
  base_url: https://api.deepseek.com/v1
```

然后 `export DEEPSEEK_API_KEY=...`。执行器依然留在本地。

## 六个设计决定

**1. 模型是可替换的。**
上层只依赖 `LLM.chat(messages) -> str` 这一个方法。Ollama、OpenAI 兼容接口、
测试里的脚本模型，三者实现同一个接口，换模型不用动业务代码。

**2. 失败是显式的，而且每一层都有兜底。**
规划器遇到非法 JSON 会标 `plan["degraded"] = true` 并记下原因，而不是安静地返回空计划；
没有 ChromaDB → 退回内存后端；没有 embedding 模型 → 退回哈希向量。
降级一律写日志，不假装一切正常。

**3. 工具签名要进 prompt，否则模型只会填空参数。**
只告诉模型"有哪些工具"不够，7B 会把 `parameters` 留在 `{}`，调用必然失败。
现在把签名（`write_file(path, content)`）渲染进规划 prompt，模型才填得出参数。
这一条是跑真模型才发现的，单测里早就"通过"了。

**4. 模型说自己做了 ≠ 真的做了。**
子任务没落到具体工具上（走"模型自己执行"这条路）时，结果标记 `verified = False`，
`run()` 汇总成 `unverified` 计数，CLI 明确提示"结果未经验证"。
早期版本这里一律报成功，而文件根本没被创建。

**5. 文件沙箱，读写分开，路径相对项目根解析。**
`allowed_paths` 可读可写，`read_only_paths` 只读。相对路径相对**项目根**解析，
再 `resolve()` 判断是否越界。踩过的坑：按沙箱目录解析会把 `workspace/a.md`
拼成 `workspace/workspace/a.md`。

**6. 子任务之间的数据流是显式约定。**
规划阶段不知道上一步会产出什么，所以用 `{{previous}}` 占位，执行时替换成上一
个子任务的结果。比"让模型猜上一步结果"可靠 —— 实测 7B 能正确写出这个占位符。

## 已知限制

写在这里，因为它们是真实存在的：

1. **规划质量取决于模型。** 7B 输出的 JSON 偶尔会带多余文字，靠 `_extract_json` 兜，但兜不干净。
2. **写入的内容质量也取决于模型。** 实测 7B 有时会把上下文原样倒进文件，而不是真的总结成三句话。
   架构能保证"文件确实被创建了"，保证不了"写得好"。
3. **反思是单轮自评**，没有跨任务的成功率统计，也没有"这条经验后来有没有用上"的反馈。
3. **哈希向量只是兜底。** 它的余弦分数和真实 embedding 不可比，所以 `--offline` 时检索阈值会自动降为 0。
4. **执行是串行的。** 没有并发、没有单步超时、没有中断恢复。
5. **`code_execution` 没有实现**，所以配置里是 `false` —— 不想在配置里假装支持。
6. **长期记忆是关键词匹配**，不是语义检索；记忆多了会退化。

## 目录结构

```
├── config/
│   ├── config.yaml            # 模型、检索、记忆、沙箱路径
│   └── prompts/               # 规划 / 执行 / 反思的提示词
├── src/smallagent/
│   ├── llm/client.py          # Ollama / OpenAI 兼容 / 脚本模型
│   ├── planner/               # 任务拆解
│   ├── executor/              # 工具注册表 + 沙箱 + 重试
│   ├── memory/                # 短期 / 长期 / 反思
│   ├── rag/                   # 向量化、存储、检索、切分
│   ├── core/agent.py          # 把上面这些串起来
│   └── cli.py                 # python -m smallagent
├── tests/                     # 44 个测试，全部离线
└── knowledge_base/documents/  # 放你自己的资料
```

24 个源文件、约 2500 行 Python，44 个测试。

## 许可

MIT