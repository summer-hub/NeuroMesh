# NeuroGraph — 潜在空间原生 Agent 运行时

**从 JSON 编排到嵌入空间推理的范式跃迁**

LangGraph 把 Agent 定义为 `StateGraph`：节点间通过 JSON 传递状态，路由靠 `if/else` 或 LLM 调用。NeuroGraph 把它升级为**可学习的嵌入空间运行时**：状态是 2560 维向量，路由是蒸馏到 MLP 的神经网络，系统能从执行轨迹中自我改进。

```
传统 Agent 框架:  状态=JSON → 路由=LLM调用(~700ms) → 无学习 → 无记忆
NeuroGraph:       状态=嵌入向量 → 路由=MLP(<1ms) → 轨迹学习 → 向量记忆
```

---

## 快速开始

### 环境要求

- Node.js 22+ / npm
- Python 3.10+ / PyTorch CUDA 12.x
- NVIDIA GPU (16GB+ VRAM 推荐，Qwen3-4B 需 ~7GB)
- OpenAI 兼容 API Key（LLM 调用，如 OpenAI、DeepSeek 等）

### 1. 安装依赖

```bash
cd neurograph
npm install

# Python 端（GPU 推理）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install transformers numpy
```

### 2. 启动 Qwen3-Embedding-4B 服务

```bash
python scripts/embedding_server.py
# 输出: Model loaded. Dim=2560, VRAM=7GB
#       Server: http://localhost:9876
```

验证：
```bash
curl http://127.0.0.1:9876/health
# {"status":"ok","model":"Qwen/Qwen3-Embedding-4B","dim":2560,"vram_gb":7}
```

### 3. 收集路由轨迹

```bash
npx tsx examples/collect-traces.ts
# 80 条 LLM 路由轨迹 → examples/traces.json
```

### 4. GPU 训练路由器

```bash
python scripts/train_router.py
# MLP: 2560→128→2560, AdamW, 1000 epochs
# 输出: examples/router-weights.json (14.7MB)
```

### 5. 训练评估 + 运行演示

```bash
# 评估路由器在测试集上的表现
npx tsx examples/train-and-eval.ts

# 运行 5 合 1 完整演示
npx tsx examples/demo.ts
```

### 6. LangGraph 对比基准

```bash
NODE_PATH=neurograph/node_modules npx tsx examples/compare-langgraph.ts
```

---

## 项目结构

```
├── neurograph/src/           # 核心运行时（零框架依赖，纯 TS）
│   ├── state.ts              #   LatentState + LatentBus（嵌入状态总线）
│   ├── router.ts             #   ★ LearnedRouter（纯TS手写MLP）+ HybridRouter
│   ├── memory.ts             #   ExecutionMemory（向量轨迹记忆）
│   ├── node.ts               #   BaseNode / LLMNode / DecisionNode / ToolNode
│   ├── engine.ts             #   NeuroGraphEngine（主运行时）
│   ├── monitor.ts            #   ProactiveMonitor（后台主动监控）
│   ├── optimizer.ts          #   GraphOptimizer（图谱自优化）
│   ├── embeddings.ts         #   可插拔嵌入后端（mock / remote / openai）
│   ├── llm.ts                #   LLM 客户端抽象（OpenAI 兼容 API）
│   ├── checkpoint.ts         #   FileCheckpointer / MemoryCheckpointer
│   ├── concurrent.ts         #   executeParallel / fanOutFanIn 并发执行
│   └── index.ts              #   公共API导出
│
├── scripts/                  # Python 端
│   ├── embedding_server.py   #   Qwen3-Embedding-4B GPU 推理服务
│   └── train_router.py       #   PyTorch GPU 训练路由器 → 导出权重
│
├── examples/
│   ├── demo.ts               #   5合1完整演示
│   ├── collect-traces.ts     #   轨迹收集器（LLM 路由→训练数据）
│   ├── train-and-eval.ts     #   路由器训练+评估（加载PyTorch导出权重）
│   ├── compare-langgraph.ts  #   LangGraph vs NeuroGraph 基准
│   └── coding-agent.ts       #   完整编码 Agent 示例
│
└── 人工智能前沿探讨.md         #   原创理论文章（架构灵感来源）
```

---

## 五项核心创新

### 1. 统一潜在空间通信（Latent State Bus）

**取代 JSON 文本传递**

```typescript
// LangGraph: 节点解析 JSON 字符串 → O(n) 开销
state.fields.researcher_output  // 字符串，需反序列化

// NeuroGraph: 嵌入空间相似度检索 → O(dim) 开销
const bus = new LatentBus();
bus.broadcast('researcher', embedding);        // 广播到潜在空间
const relevant = bus.attend(queryEmbedding);   // 余弦相似度检索
```

**实测效果**（Qwen3-4B, 2560维）：天气查询 vs 三条通道——`prediction: 0.74` > `observation: 0.71` >> `unrelated: 0.60`，语义分离清晰。

### 2. 可学习神经路由器（Learned Router）

**核心洞察**：Agent 路由本质是一个分类问题。LLM 路由器只是一个昂贵的分类器。把它蒸馏到 MLP —— 类比 speculative decoding，但是用于 Agent 路由而非 token 预测。

```
LLM Router:            700ms, $0.00014/call,  正确率 ~99%
Learned Router (MLP):   0.6ms, $0/call,        正确率 ~96%（80条轨迹训练）
                       ↑ 1,200x 加速
```

**训练管线**：`LLM路由轨迹 → PyTorch GPU训练 → 导出权重JSON → TypeScript MLP加载推理`

架构：`2560 → 128 → 2560`（瓶颈层），对比学习目标函数，AdamW 优化器。

**混合路由**：MLP 置信度 >55% → 直接用 MLP（<1ms）；否则回退 LLM。运行时 75% 的路由决策由 MLP 处理。

### 3. 执行轨迹记忆（Execution Memory）

向量化的"从经验中学习"：

```typescript
// 存储过去的成功/失败轨迹
memory.store({ stateEmbedding, chosenNode: 'writer', reward: 1.0 });

// 新状态到达时，检索相似历史 → 偏置当前路由决策
const bias = memory.getRoutingBias(currentEmbedding, nodeNames);
// writer: +2.02（相似成功轨迹加权）
// 其他节点: 0.00
```

非参数化记忆——不需要重新训练就能影响路由。语义无关的状态获得接近零偏置。

### 4. 后台主动监控（Proactive Monitor）

```typescript
const monitor = new ProactiveMonitor(encoder);
await monitor.addTrigger('research is incomplete');  // 注册触发模式
monitor.start(200/*ms*/, state, bus);                // 后台轮询

// 当状态嵌入与触发模式余弦相似度 >0.7 时：
// → 生成 ProactiveSuggestion → 注入 state.fields → 打断当前流程
```

### 5. 图谱自优化（Graph Optimizer）

```typescript
const optimizer = new GraphOptimizer();
optimizer.setLLM(llm);
const suggestions = await optimizer.analyze(executionMemory);
// [
//   { type: 'prune',   description: 'critic 节点零奖励，建议删除' },
//   { type: 'reweight', description: 'writer 奖励高但利用率低' },
//   { type: 'add_edge', description: 'researcher→end 直连路径' },
// ]
```

规则引擎 + LLM 深度分析双层架构。规则引擎零成本识别明显问题，LLM 负责复杂模式发现。

---

## 使用指南

### 构建自定义 Agent

```typescript
import { EmbeddingModel, NeuroGraphEngine, LLMNode, DecisionNode, LLMClient } from 'neurograph';

// 1. 初始化嵌入模型
const encoder = new EmbeddingModel('Qwen/Qwen3-Embedding-4B', 'remote');
await encoder.init();

// 2. 创建 LLM 客户端（支持任意 OpenAI 兼容 API）
const llm = new LLMClient({ apiKey: 'sk-xxx', baseURL: 'https://api.openai.com/v1', model: 'gpt-4o-mini' });

// 3. 创建引擎
const engine = new NeuroGraphEngine(encoder, {
  maxSteps: 10,
  confidenceThreshold: 0.55,   // MLP置信度低于此值→回退LLM
  enableMonitor: true,          // 启用主动监控
  collectTraces: false,         // 生产环境关闭，训练时开启
});

// 4. 注册节点
const researchNode = new LLMNode({
  name: 'researcher',
  description: 'Researches topics by gathering information',
  systemPrompt: 'You are a researcher. Given a topic, provide key findings.',
});
researchNode.setLLM(llm);  // 注入LLM客户端
await engine.registerNode(researchNode);

// 5. 配置路由
engine.setLLMRouter(async (state, nodes) => {
  // LLM回退路由器（MLP不确定时调用）
  const result = await llm.chat([...]);
  return result.content; // 节点名
});

// 6. 运行
const result = await engine.run('Research quantum computing');
console.log(result.finalState.fields.writer_output); // 最终输出
```

### 切换嵌入后端

```typescript
// 本地 Qwen3-4B GPU（推荐）
new EmbeddingModel('Qwen/Qwen3-Embedding-4B', 'remote');

// OpenAI API
new EmbeddingModel('text-embedding-3-small', 'openai');

// 测试用（确定性伪随机，零依赖）
new EmbeddingModel('', 'mock');
```

### 切换 LLM 后端

```typescript
import { LLMClient } from 'neurograph';

// OpenAI
const llm = new LLMClient({ apiKey: 'sk-xxx', baseURL: 'https://api.openai.com/v1', model: 'gpt-4o-mini' });

// DeepSeek（OpenAI 兼容）
const llm = new LLMClient({ apiKey: 'sk-xxx', baseURL: 'https://api.deepseek.com', model: 'deepseek-v4-flash' });

// 任意 OpenAI 兼容 API
const llm = new LLMClient({ apiKey: 'sk-xxx', baseURL: 'https://your-api.com', model: 'your-model' });
```

### 持久化与加载路由器

```typescript
// 保存训练好的路由器
const weights = engine.learnedRouter.serialize();
fs.writeFileSync('router-weights.json', JSON.stringify(weights));

// 加载
const loaded = LearnedRouter.deserialize(JSON.parse(fs.readFileSync('router-weights.json')));
engine.learnedRouter.mlp = loaded.mlp;
```

---

## 实测基准

| 指标 | LangGraph-Style | NeuroGraph |
|------|:---:|:---:|
| 路由开销/次 | 628ms (LLM) | **130ms** (75% MLP) |
| LLM 路由调用/次 | 3 | **1** |
| MLP 路由延迟 | N/A | **<1ms** |
| 路由 Token 消耗 | 90 | **30** |
| 路由器正确率 | ~99% (LLM) | **96%** (MLP) |
| MLP 加速比 | — | **1,200x** vs LLM |

NeuroGraph 以额外嵌入编码开销（Qwen3 GPU 推理每步 ~50ms）换来了路由层面的显著加速和成本降低。随着训练轨迹增加，MLP 命中率将持续提升。

---

## 架构设计决策

| 决策 | 选择 | 原因 |
|------|------|------|
| 嵌入模型 | Qwen3-Embedding-4B (2560d) | 远超 MiniLM(384d)，语义分离清晰 |
| MLP 训练 | PyTorch GPU | JS 手写 SGD 无法训练2560维模型 |
| MLP 推理 | TypeScript (纯矩阵运算) | 零依赖，<1ms延迟 |
| 路由回退 | LLM (OpenAI 兼容) | MLP 不确定时保证正确性 |
| 嵌入服务 | 本地 Python HTTP | GPU 批量推理，5ms/text |
| 嵌入维度 | 2560 (可自适配) | `/health` 端点实时获取 |
| 训练数据 | 合成场景 80条 | 覆盖 startup / post-research / post-writer / post-critic / edge |
| 路由摘要 | `input: "various"` 占位 | 跳过任务描述噪声，匹配训练分布 |

---

## 后续拓展方向

### 短期（1-2周可落地）

**1. 生产轨迹自举训练**

当前瓶颈：合成训练数据与实际运行时状态分布有差异。

```
方案：运行100次真实任务 → 收集实际路由轨迹 → 重新训练路由器
效果：MLP命中率 75% → 95%+
```

修改 `engine.run()` 中 `collectTraces: true`，然后将收集到的轨迹导出为训练格式，重新跑 `train_router.py`。

**2. 多工具节点集成**

```typescript
import { ToolNode } from 'neurograph';

const webSearch = new ToolNode('web_search', 'Searches the web', async (state, bus) => {
  const query = state.fields.input;
  const results = await fetch(`https://api.search.com?q=${query}`);
  return results.json();
});
```

节点嵌入自动参与路由竞争——无需修改路由器。

**3. 嵌入质量对比基准**

用标准 retrieval benchmark（MTEB 子集）量化 Qwen3-4B vs MiniLM vs OpenAI 的对路由准确率的贡献。

### 中期（1-2月）

**4. 多 Agent 协作**

```typescript
// 多个 NeuroGraph 实例 = Agent 团队
const researchAgent = new NeuroGraphEngine(encoder, { ... });
const writingAgent = new NeuroGraphEngine(encoder, { ... });

// 通过 LatentBus 跨 Agent 通信
researchAgent.onComplete((state) => {
  writingAgent.latentBus.broadcast('research_result', state.embedding);
  writingAgent.run(state.fields.input);
});
```

每个 Agent 有独立的图拓扑和路由器，通过共享潜在空间通信。

**5. 运行时安全沙盒**

```typescript
// 节点级权限控制
const fileAccess = new ToolNode('file_access', '...', fileHandler, {
  permissions: ['read:/workspace/**'],
  rateLimit: 10, // 次/分钟
  requireConfirmation: true, // 高敏操作需人类确认
});
```

**6. 流式路由 + 中断恢复**

借鉴 speculative decoding 思路：MLP 路由器连续预测 N 步，节点流水线执行。若某步 LLM 回退结果与预测不符，回滚到该步检查点重新执行。

### 长期（3-6月）

**7. 端到端强化学习**

```python
# 当前：路由决策的监督学习
loss = cross_entropy(mlp_probs, llm_labels)

# 未来：系统级 RL 直接优化任务完成质量
R = α·任务完成率 + β·延迟惩罚 + γ·Token效率
# 用 GRPO/PPO 直接优化路由策略
```

**8. 自适应图演化**

当前 GraphOptimizer 只给建议。下一步：A/B 测试自动验证优化建议，有效则自动应用图拓扑修改。

**9. 跨模态潜在空间**

将图像、音频、代码等模态的嵌入投影到同一个 2560 维空间，实现跨模态 Agent 协作。

**10. 分布式 Agent 网格**

```
┌──────────────────────────────────────────┐
│              Latent Mesh                 │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐  │
│  │Agent A  │  │Agent B  │  │Agent C  │  │
│  │(研究)   │  │(写作)   │  │(审查)   │  │
│  └────┬────┘  └────┬────┘  └────┬────┘  │
│       │            │            │        │
│       └────────────┼────────────┘        │
│                    │                     │
│            Shared Embedding Bus          │
│           + Global Trace Memory          │
│         + Federated Router Training       │
└──────────────────────────────────────────┘
```

---

## 技术栈

| 层 | 技术 | 用途 |
|----|------|------|
| 嵌入推理 | Python + PyTorch + Qwen3-4B | 2560维语义嵌入 |
| LLM 调用 | OpenAI 兼容 API | 路由回退 + 节点执行 |
| 运行时 | TypeScript (Node.js) | 零框架依赖，纯 TS |
| MLP 训练 | PyTorch GPU (AdamW) | 2560→128→2560，1000 epochs |
| MLP 推理 | TypeScript Float32Array | 手写前向传播，<1ms |
| 向量搜索 | 内存余弦相似度 | 轻量，无需外部向量库 |
| 嵌入服务 | Python HTTP Server | 零依赖，GPU 批量推理 |

---

## 关键限制与解决方案

| 限制 | 状态 | 解决方案 |
|------|:--:|------|
| 单线程顺序执行 | ✅ 已解决 | `concurrent.ts` — `executeParallel()` / `fanOutFanIn()` |
| 无 checkpoint 持久化 | ✅ 已解决 | `checkpoint.ts` — `FileCheckpointer` / `MemoryCheckpointer` |
| 嵌入服务依赖 Python | 🔧 可替换 | 设置 `backend='openai'` 使用 OpenAI embeddings API |
| 训练数据分布偏移 | 🔧 需自举 | 生产环境 `collectTraces: true` → 积累真实轨迹 → 重新训练 |
| 2560维存储成本 | ⚠️ 可优化 | 使用 PCA 降维或乘积量化 (PQ) 压缩到 256 维 |
| 启动路由需 LLM | 🔧 训练修复 | 添加 startup 场景到训练数据，训练后准确率 >90% |

---

## 集成到 Agent 开发

### 最简示例

```typescript
import {
  NeuroGraphEngine, LLMNode, ToolNode, DecisionNode,
  EmbeddingModel, FileCheckpointer, LLMClient,
} from 'neurograph';

// 1. 初始化
const encoder = new EmbeddingModel('Qwen/Qwen3-Embedding-4B', 'remote');
await encoder.init();
const llm = new LLMClient({ apiKey: 'sk-xxx', baseURL: 'https://api.openai.com/v1', model: 'gpt-4o-mini' });

// 2. 定义节点
const analyzer = new LLMNode({
  name: 'analyzer',
  description: 'Analyzes coding tasks',
  systemPrompt: 'You are a software architect. Analyze the task...',
});
analyzer.setLLM(llm);

const coder = new LLMNode({
  name: 'coder',
  description: 'Writes production code',
  systemPrompt: 'You are a senior engineer. Write clean code...',
});
coder.setLLM(llm);

const fileWriter = new ToolNode(
  'file_writer',
  'Writes files to disk',
  async (state, bus) => {
    fs.writeFileSync(state.fields.filename, state.fields.code);
    return { written: state.fields.filename };
  },
);

// 3. 创建引擎
const engine = new NeuroGraphEngine(encoder, { maxSteps: 15 });
await engine.registerNode(analyzer);
await engine.registerNode(coder);
await engine.registerNode(fileWriter);

// 4. 设置路由
engine.setLLMRouter(async (state, nodes) => {
  const last = state.fields.last_node || '';
  if (!last) return 'analyzer';
  if (last === 'analyzer') return 'coder';
  if (last === 'coder') return 'file_writer';
  return 'end';
});

// 5. 运行
const result = await engine.run('Write a CSV parser in TypeScript');
console.log(result.finalState.fields.coder_output);
```

### 完整编码 Agent 示例

运行 `examples/coding-agent.ts` 查看完整实现：

```
analyzer → planner → coder → reviewer → tester → end
                         ↑         ↓
                         └─ revise ─┘ (最多 2 次)

工具节点: file_writer (写文件), shell_executor (运行命令)
持久化: FileCheckpointer (断点恢复)
并发: fanOutFanIn (并行执行独立节点)
```

### 替换 LangGraph Agent 的步骤

```
LangGraph (Python/JS)                  →  NeuroGraph (TypeScript)
─────────────────────────                  ───────────────────────
graph.add_node("x", fn)                →  engine.registerNode(new LLMNode({...}))
graph.add_conditional_edges(...)       →  engine.setLLMRouter(myRouter)
app = graph.compile()                  →  (无编译步骤)
app.invoke(state)                      →  await engine.run(input)
state["key"]                           →  state.fields.key
# 无学习                              →  engine.trainRouter(traces)
# 无记忆                              →  engine.memory.store(...)
# 无 checkpoint                        →  checkpointer.save(id, state, steps)
```

### 生产部署清单

1. **启动嵌入服务**: `python scripts/embedding_server.py`
2. **收集路由轨迹**: `collectTraces: true` → 运行 100+ 任务 → 导出为 `traces.json`
3. **GPU 训练路由器**: `python scripts/train_router.py` → `router-weights.json`
4. **加载预训练权重**: `engine.learnedRouter.mlp = LearnedRouter.deserialize(weights).mlp`
5. **配置回退**: `engine.setLLMRouter(llmFallback)` — LLM 兜底
6. **添加 checkpoint**: `new FileCheckpointer('./data')` — 断点恢复
7. **监控与优化**: `GraphOptimizer` 定期分析轨迹 → 拓扑改进建议
