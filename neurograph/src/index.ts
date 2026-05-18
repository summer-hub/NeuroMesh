// NeuroGraph — Latent-Native Agent Runtime
//
// A drop-in replacement for LangGraph-style orchestration that replaces:
//   JSON state  → Latent embedding bus
//   if/else routing → Learned neural router
//   Stateless runs → Execution trace memory
//   Reactive-only  → Proactive background monitor
//   Manual tuning  → Data-driven graph optimizer

export { EmbeddingModel } from './embeddings.js';
export type { EmbeddingBackend } from './embeddings.js';

export { LatentState, LatentBus, cosineSim, dotProduct, softmax, normalize } from './state.js';
export type { LatentStateSnapshot, ChannelMatch, BroadcastEntry } from './state.js';

export { ExecutionMemory } from './memory.js';
export type { ExecutionTrace, MemoryStats } from './memory.js';

export { BaseNode, LLMNode, DecisionNode, ToolNode } from './node.js';
export type { NodeResult, NodeType, LLMNodeConfig } from './node.js';

export {
  LearnedRouter,
  HybridRouter,
  createLLMRouter,
} from './router.js';
export type { RouterDecision, LLMRouteFn } from './router.js';

export { NeuroGraphEngine } from './engine.js';
export type { EngineConfig, StepRecord, EngineResult } from './engine.js';

export { ProactiveMonitor } from './monitor.js';
export type { ProactiveSuggestion } from './monitor.js';

export { LLMClient } from './llm.js';
export type { LLMConfig, ChatMessage, ChatResult } from './llm.js';

export { GraphOptimizer } from './optimizer.js';
export type { OptimizationSuggestion } from './optimizer.js';

export { FileCheckpointer, MemoryCheckpointer } from './checkpoint.js';
export type { CheckpointData, Checkpointer } from './checkpoint.js';

export { executeParallel, fanOutFanIn } from './concurrent.js';
export type { ParallelTask, ParallelResult } from './concurrent.js';
