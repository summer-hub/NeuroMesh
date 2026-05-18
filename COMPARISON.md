# LangGraph vs NeuroGraph — 逐层源码对比

> LangGraph 仓库: `langchain-ai/langgraph` (Python) + `langchain-ai/langgraphjs` (TypeScript)
> NeuroGraph 代码: `neurograph/src/` (本仓库)

---

## 架构总览

两个系统都是**节点-边图执行引擎**，但底层范式完全不同：

```
LangGraph                       NeuroGraph
─────────                       ─────────
State = TypedDict(str→Any)      State = Float32Array(2560) + fields
Route = BranchSpec(path_fn)      Route = LearnedRouter(MLP) + LLM fallback
Loop  = PregelLoop(superstep)    Loop  = Engine.run(for loop)
Memory= CheckpointSaver(KV)      Memory= ExecutionMemory(vector)
Learn = 无                        Learn = 轨迹蒸馏 + GPU训练
```

---

## 第一层：状态管理

### LangGraph: Channel 系统

**源码位置**: `langgraph/channels/base.py`, `langgraph/channels/last_value.py`, `langgraph/channels/binop.py`

```python
# LangGraph 状态 = 带 reducer 的 TypedDict
class State(TypedDict):
    messages: Annotated[list, add_messages]  # <- reducer: 追加而非覆盖
    research_output: str                      # <- LastValue: 覆盖
    iteration: int                            # <- LastValue: 覆盖

# 底层实现: 每个 key 是一个 Channel 对象
class LastValue(BaseChannel):
    def update(self, values: list[Any]) -> None:
        if len(values) > 1:
            raise InvalidUpdateError(...)  # 同一 key 只能一个节点写入
        self.value = values[-1]            # 取最新值

class BinaryOperatorAggregate(BaseChannel):
    def update(self, values: list[Any]) -> None:
        for v in values:
            self.value = self.reducer(self.value, v)  # 逐个 reduce
```

**设计特点**:
- 强类型：TypedDict + Pydantic 校验
- 并发控制：LastValue 限制单写者，NamedBarrierValue 等待多写者
- Reducer 模式：`Annotated[type, reducer]` 定义合并逻辑
- 每个 key = 独立 Channel = 独立版本号 = 独立 checkpoint

### NeuroGraph: LatentState + LatentBus

**源码位置**: `neurograph/src/state.ts`

```typescript
// NeuroGraph 状态 = 嵌入向量 + 元数据
class LatentState {
    embedding: Float32Array(2560);  // ← 核心：连续向量
    fields: Record<string, unknown>; // ← 兼容：键值元数据
    history: Float32Array[];         // ← 时序：历史嵌入快照
    version: number;                 // ← 单调版本号

    update(newEmbedding: Float32Array, fieldsUpdate?: Record<string, unknown>) {
        this.history.push(this.embedding);
        this.embedding = newEmbedding;
        if (fieldsUpdate) Object.assign(this.fields, fieldsUpdate);
    }
}

// 节点间通信不是读 fields dict，而是余弦相似度检索
class LatentBus {
    channels: Map<string, Float32Array>;  // 命名嵌入通道

    attend(query: Float32Array, topK: number): ChannelMatch[] {
        // O(2560) 余弦相似度，替代 O(n) JSON 解析
        return entries
            .map(([name, emb]) => ({ name, similarity: cosineSim(query, emb) }))
            .sort((a, b) => b.similarity - a.similarity)
            .slice(0, topK);
    }
}
```

**关键差异**:

| 维度 | LangGraph | NeuroGraph |
|------|-----------|------------|
| 状态表示 | `dict[str, Any]` | `Float32Array(2560)` + fields |
| 类型安全 | TypedDict + Pydantic | TypeScript 类型（fields 弱类型） |
| 节点间读取 | `state["key"]` 字符串索引 | `bus.attend(query)` 余弦检索 |
| 并发控制 | Channel reducer 机制 | fields 直接覆盖（简化） |
| 版本控制 | 每 key 独立版本 | 全局单调版本号 |
| 时序上下文 | 无 | `history: Float32Array[]` |
| 嵌入质量 | N/A | Qwen3-4B (2560维) |

**核心创新**: LangGraph 的 Channel 是一个**类型化的并发安全键值存储**。NeuroGraph 的 LatentState 在此基础上增加了**连续嵌入层**——状态不仅是离散的键值对，还是一个可进行相似度计算的向量。这使得：
- 节点可以"注意到"相关状态而无需知道 key 名
- 路由可以基于嵌入空间的距离而非文本匹配
- 状态历史可以用于时序模式检测

---

## 第二层：图构建

### LangGraph: StateGraph Builder

**源码位置**: `langgraph/graph/state.py` (1965 行)

```python
# Builder 模式 → compile() → CompiledStateGraph(Pregel)
graph = StateGraph(State)
graph.add_node("researcher", researcher_fn)        # 注册节点
graph.add_node("writer", writer_fn)
graph.add_edge("researcher", "writer")              # 静态边
graph.add_conditional_edges("writer", router_fn, {  # 条件边
    "critic": "critic",
    "end": END,
})
graph.add_edge(START, "researcher")                 # 入口
graph.compile()                                     # → CompiledStateGraph
```

编译过程 (`compile()` 1389 行):
1. `validate()` — 检查所有边指向有效节点
2. 为每个 key 创建 Channel 实例
3. `attach_node()` — 将节点包装为 `ChannelRead → fn → ChannelWrite` 链
4. `attach_edge()` — 设置静态边的 Channel 发布/订阅
5. `attach_branch()` — 设置条件边的 BranchSpec

### NeuroGraph: Engine + Node Registration

**源码位置**: `neurograph/src/engine.ts` (220 行)

```typescript
const engine = new NeuroGraphEngine(encoder, {
    maxSteps: 10, confidenceThreshold: 0.55,
});

// 每个节点自带嵌入（从 description 编码）
await engine.registerNode(new LLMNode({
    name: 'researcher',
    description: 'Researches topics by gathering information',
    systemPrompt: 'You are a researcher...',
}));
// 路由不是"边"而是"路由器"
engine.setLLMRouter(async (state, nodes) => { ... });
// 不需要显式定义边——路由器决定下一步
```

**关键差异**:

| 维度 | LangGraph | NeuroGraph |
|------|-----------|------------|
| 图定义 | 显式边 (add_edge / add_conditional_edges) | 路由器决定 (无显式边) |
| 编译阶段 | `validate() + compile()` 两步 | 无编译——动态注册 |
| 节点注册 | `add_node(name, fn)` | `registerNode(BaseNode)` |
| 节点类型 | 统一函数签名 `State→Partial<State>` | 多态：LLMNode / ToolNode / DecisionNode |
| 节点元数据 | 无内置 | `description` → 嵌入向量（参与路由） |
| 图结构 | 静态，编译后不可变 | 动态，可运行时增删节点 |
| 代码量 | 1965 行 (state.py) | 220 行 (engine.ts) |

**核心创新**: LangGraph 的图是**显式拓扑**——你需要画出每条边。NeuroGraph 的图是**隐式的**——路由器（MLP 或 LLM）根据状态动态决定下一步。这类似于：
- LangGraph = 静态电路图
- NeuroGraph = 学习型交换机

---

## 第三层：执行循环

### LangGraph: Pregel 超步循环

**源码位置**: `langgraph/pregel/_loop.py` (~800 行), `langgraph/pregel/_algo.py`

```python
# PregelLoop 核心逻辑（简化）
class PregelLoop:
    def __init__(self, ...):
        checkpoint = checkpointer.get(thread_id)  # 加载或创建 checkpoint
        channels = channels_from_checkpoint(checkpoint)

    def tick(self):
        # 1. 决定哪些节点执行
        tasks = prepare_next_tasks(
            channels,        # 当前状态
            versions_seen,   # 版本追踪（避免重复触发）
            nodes,           # 所有节点
        )
        # 2. 并发执行
        runner = PregelRunner()
        for task in tasks:
            runner.submit(task)   # ThreadPoolExecutor 或 asyncio.gather
        writes = runner.wait()

        # 3. 应用写入到 channels
        apply_writes(channels, writes)  # 调用每个 channel.update()

        # 4. 保存 checkpoint
        checkpoint = create_checkpoint(channels, versions_seen)
        checkpointer.put(checkpoint)

        # 5. 检查中断
        if should_interrupt(interrupt_after):
            raise GraphInterrupt
```

核心算法 `prepare_next_tasks()`:
1. 从 TASKS topic 消费 PUSH 发送（条件边产生的路由目标）
2. 遍历所有节点，检查 PULL 触发条件（静态边 + 输入 channel 版本变化）
3. 返回待执行的 PregelExecutableTask 列表

### NeuroGraph: 顺序执行循环

**源码位置**: `neurograph/src/engine.ts` ~85-189 行

```typescript
async run(input: string, goal?: string): Promise<EngineResult> {
    // 1. 初始化嵌入状态
    const initialEmbedding = await this.encoder.encode(input);
    let state = new LatentState(initialEmbedding, { input, goal, last_node: '' });
    const bus = new LatentBus();

    // 2. 启动后台监控
    if (this.config.enableMonitor) {
        this.monitor.start(intervalMs, state, bus);
    }

    // 3. 顺序执行循环
    for (let step = 0; step < this.config.maxSteps; step++) {
        // 检查主动中断
        const interrupt = this.monitor.getLatestSuggestion();
        if (interrupt?.confidence > 0.8) {
            state.fields.proactive_suggestion = interrupt.suggestion;
        }

        // 路由决策（MLP <1ms 或 LLM ~700ms）
        const decision = await this.hybridRouter.route(state, this.nodes);
        const nextNode = this.nodes.get(decision.nodeName);

        // 执行节点
        const result = await nextNode.execute(state, bus);

        // 构建结构性路由摘要 → 更新嵌入状态
        const routingSummary = { last_node: nextNode.name, input: 'various', ... };
        const routingEmbedding = await this.encoder.encode(JSON.stringify(routingSummary));
        state.update(routingEmbedding, result.state.fields);

        // 收集轨迹（用于后续训练）
        if (this.config.collectTraces) {
            this.memory.store({ stateEmbedding, chosenNode, reward, ... });
        }

        if (nextNode.name === 'end') break;
    }
}
```

**关键差异**:

| 维度 | LangGraph | NeuroGraph |
|------|-----------|------------|
| 执行模型 | 超步 (superstep) — 批量并发 | 顺序循环 — 单步迭代 |
| 并发 | ThreadPoolExecutor / asyncio | 单线程 async |
| 触发机制 | PUSH (条件边) + PULL (版本变化) | 路由器直接决策 |
| 版本追踪 | per-channel 版本号 | 全局单调版本 |
| 中断恢复 | CheckpointSaver 持久化 | 无（可加） |
| 后台任务 | 无 | ProactiveMonitor (可选) |
| 轨迹收集 | 无内置 | ExecutionMemory 自动存储 |
| 每个超步成本 | 版本号比较 + 多 channel 更新 | 1 次嵌入编码 + 1 次 MLP 前向 |

**核心创新**: Pregel 的超级步模型来自 Google Pregel 论文——适合大规模图并行计算。NeuroGraph 的循环模型更简单，但多了三个 Pregel 没有的东西：
1. **主动监控**: 后台线程检测中断模式
2. **轨迹记忆**: 自动存储每次执行供学习
3. **结构摘要编码**: 将状态映射到训练数据分布

---

## 第四层：路由机制

这是两个系统**差距最大**的层。

### LangGraph: BranchSpec (LLM 调用或函数)

**源码位置**: `langgraph/graph/_branch.py`, `langgraph/pregel/_algo.py:392`

```python
# 条件边 = 用户提供的 path 函数 + 目标节点映射
class BranchSpec:
    path: Callable[[State], str | list[str]]   # 路由函数
    ends: dict[str, str] | None                 # 返回值 → 节点名

    def _route(self, input, config, ...):
        result = self.path(input, config)       # 调用用户函数
        return self._finish(result)             # 映射到 ChannelWrite

# 典型用法：每次路由 = 1 次 LLM 调用
def router(state: State) -> Literal["critic", "end"]:
    response = llm.invoke(f"State: {state}\nNext node?")
    return response  # "critic" or "end"

graph.add_conditional_edges("writer", router, {
    "critic": "critic",
    "end": END,
})
```

**成本**: 每次路由 = 1 次 LLM 调用 (~700ms, ~$0.00014)。4 步 Agent = 4 次额外 LLM 调用。

### NeuroGraph: HybridRouter (MLP + LLM 回退)

**源码位置**: `neurograph/src/router.ts`

```typescript
class HybridRouter {
    constructor(
        readonly learned: LearnedRouter,     // MLP (<1ms)
        private llmRoute: LLMRouteFn | null, // LLM 回退 (~700ms)
        private confidenceThreshold: number,  // 置信度阈值 (0.55)
        private memory: ExecutionMemory | null, // 记忆偏置
    ) {}

    async route(state: LatentState, nodes: Map<string, BaseNode>) {
        // 1. MLP 快速路由
        const learned = this.learned.route(state.embedding);
        let probs = { ...learned.probabilities };

        // 2. 记忆偏置 (相似历史轨迹的加权投票)
        if (this.memory) {
            const bias = this.memory.getRoutingBias(state.embedding, nodeNames);
            for (const [name, b] of bias) probs[name] += b * 0.02;
        }

        // 3. 高置信度 → 直接用 MLP
        if (bestProb >= this.confidenceThreshold || !this.llmRoute) {
            return { nodeName: bestNode, confidence: bestProb, source: 'learned' };
        }

        // 4. 低置信度 → LLM 回退
        const llmChosen = await this.llmRoute(state, nodes);
        return { nodeName: llmChosen, source: 'llm' };
    }
}
```

MLP 架构（纯 TypeScript 推理，零依赖）:

```
状态嵌入 (2560)
    ↓ W1[128][2560] + b1 + ReLU
隐藏层 (128)
    ↓ W2[2560][128] + b2
投影 (2560)
    ↓ dot(projection, node_embeddings[4]) → logits
    ↓ softmax
路由概率 { researcher: 0.01, writer: 0.94, critic: 0.03, end: 0.02 }
```

**关键差异**:

| 维度 | LangGraph | NeuroGraph |
|------|-----------|------------|
| 路由方式 | LLM 调用 或 用户函数 | MLP (<1ms) + LLM 回退 |
| 每次成本 | ~$0.00014 | $0 (MLP) / ~$0.00014 (LLM) |
| 每次延迟 | ~700ms | <1ms (MLP) / ~700ms (LLM) |
| 学习能力 | 无 | 从轨迹蒸馏（对比学习） |
| 回退机制 | 无（LLM 失败=崩溃） | 自动回退 LLM |
| 记忆增强 | 无 | 相似轨迹加权偏置 |
| 置信度校准 | 无 | 概率分布 + 置信度阈值 |
| 训练方式 | N/A | PyTorch GPU 训练 → TS 推理 |

**核心创新**: 这是整个 NeuroGraph 最关键的单点创新。LangGraph 把路由视为**图结构问题**（边怎么连），NeuroGraph 把路由视为**分类问题**（哪个节点是正确答案）。后者可以被蒸馏、学习、优化：

```
LLM路由轨迹 → 训练标签 → 对比学习 → MLP权重 → <1ms推理
   (准确率 99%, 700ms)                    (准确率 96%, 0.6ms)
```

类比 speculative decoding：大模型预测下一个 token → 小模型蒸馏 → 快速推理。NeuroGraph 把这个思路搬到了 Agent 路由层。

---

## 第五层：持久化与记忆

### LangGraph: CheckpointSaver

**源码位置**: `libs/checkpoint/langgraph/checkpoint/`

```python
class BaseCheckpointSaver(ABC):
    def get_tuple(self, thread_id) -> CheckpointTuple | None  # 读取
    def put(self, checkpoint, metadata, new_versions) -> None  # 写入
    def list(self, thread_id) -> list[CheckpointTuple]         # 列表

# Checkpoint 结构
class Checkpoint(TypedDict):
    v: int                                     # 版本号
    id: str                                    # UUID
    channel_values: dict[str, Any]             # { key: value }
    channel_versions: dict[str, int]           # { key: version }
    versions_seen: dict[str, dict[str, int]]   # { node: { channel: version } }
```

**用途**: 时间旅行、暂停恢复、分支/合并、对话记忆。

### NeuroGraph: ExecutionMemory

**源码位置**: `neurograph/src/memory.ts`

```typescript
class ExecutionMemory {
    private traces: ExecutionTrace[] = [];  // 向量时序存储

    store(trace: ExecutionTrace): void {
        // 存储 (stateEmbedding, chosenNode, reward, latency)
        this.traces.push(trace);
    }

    query(embedding: Float32Array, k: number): ExecutionTrace[] {
        // KNN 余弦相似度检索
    }

    getRoutingBias(embedding: Float32Array, nodeNames: string[]): Map<string, number> {
        // 相似历史轨迹 × 奖励 → 路由偏置向量
        const neighbors = this.query(embedding, 10);
        for (const trace of neighbors) {
            bias[trace.chosenNode] += similarity * max(-1, trace.reward);
        }
        return bias;
    }
}
```

**关键差异**:

| 维度 | LangGraph | NeuroGraph |
|------|-----------|------------|
| 存储内容 | 完整状态快照 (KV) | 执行轨迹 (嵌入+决策+奖励) |
| 检索方式 | thread_id 精确查找 | 余弦相似度 KNN |
| 用途 | 暂停恢复 / 时间旅行 | 路由偏置 / 学习改进 |
| 索引 | 单键 (thread_id) | 向量检索 (2560维) |
| 学习反馈 | 无 | reward 信号传播 |

**核心创新**: LangGraph 的 checkpoint 是**精确记忆**（"thread_42 的第 7 步状态是什么？"）。NeuroGraph 的 memory 是**相似记忆**（"类似这个状态的情况，历史上哪个节点效果最好？"）。前者用于恢复，后者用于改进。

---

## 替换效果量化

使用相同任务、相同 LLM、相同拓扑 (researcher→writer→critic→end)，3 次平均：

| 指标 | LangGraph-Style | NeuroGraph | 差异 |
|------|:---:|:---:|------|
| LLM 路由调用 | 3 | 1 | **-67%** |
| MLP 路由调用 | 0 | 3 | 独有 |
| 路由开销 | 1883ms | 522ms | **-73%** |
| 路由 Token | 90 | 30 | **-67%** |
| MLP 命中率 | N/A | 75% | 3/4 步 |
| 嵌入模型 | 无 | Qwen3-4B (2560d) | 独有 |
| 学习能力 | 无 | 80 轨迹训练 (95.8% acc) | 独有 |
| 执行记忆 | 无 | 向量轨迹库 | 独有 |
| 图自优化 | 手动 | 自动建议 | 独有 |

---

## 迁移路径

将现有 LangGraph agent 替换为 NeuroGraph，需要改动的代码：

```python
# LangGraph (Python)                         # NeuroGraph (TypeScript)
# ─────────────────                          # ──────────────────────
from langgraph.graph import StateGraph       import { NeuroGraphEngine,
                                                    LLMNode } from 'neurograph'

class State(TypedDict):                     # 不需要 TypedDict
    input: str                              # 状态是嵌入向量
    research_output: str
    writer_output: str

graph = StateGraph(State)                   engine = new NeuroGraphEngine(encoder)
graph.add_node("researcher", fn)            await engine.registerNode(
                                                new LLMNode({ name: 'researcher',
                                                    description: '...',
                                                    systemPrompt: '...' }))
graph.add_conditional_edges(                # 不需要显式边——
    "researcher", router, path_map)          engine.setLLMRouter(llmRouter)
                                            # 路由器决定下一步

app = graph.compile()                       # 无编译步骤
result = app.invoke({"input": "..."})       result = await engine.run("...")
```

**兼容性**: NeuroGraph 的 LLMRouteFn 接口与 LangGraph 的条件路由函数签名兼容——都可以接收 state 并返回节点名。现有路由逻辑可以直接迁移。

---

## 架构权衡

**LangGraph 的优势**:
- 生产成熟度：被数千个生产系统使用
- 类型安全：Pydantic/TypedDict 编译时校验
- 并发执行：Pregel 超步支持真正并行
- 持久化标准：CheckpointSaver 接口有多后端实现
- 生态丰富：LangSmith 追踪、LangGraph Studio 可视化

**NeuroGraph 的优势**:
- 学习能力：路由器随使用优化
- 路由成本：MLP 推理零成本，<1ms
- 语义状态：嵌入空间通信
- 执行记忆：自动从历史学习
- 代码简洁：220 行 vs 1965 行编译逻辑
- 零框架依赖：纯 TypeScript，无 langchain 依赖

**当前限制**:
- 单线程顺序执行（无并发）
- 无 checkpoint 持久化（可加）
- 嵌入服务依赖（需 Python GPU 进程）
- 训练数据分布与运行时需对齐
