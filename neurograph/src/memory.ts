/**
 * Execution Trace Memory — vector-backed store of past executions.
 *
 * Replaces the "stateless" nature of LangGraph with memory-based routing:
 * similar past states bias current routing decisions via similarity-weighted
 * reward propagation. Think of it as a non-parametric policy.
 */

import { cosineSim } from './state.js';

export interface ExecutionTrace {
  stateEmbedding: Float32Array;
  chosenNode: string;
  reward: number;
  latencyMs: number;
  timestamp: number;
  metadata?: Record<string, unknown>;
}

export interface MemoryStats {
  totalTraces: number;
  avgReward: number;
  nodeStats: Record<string, { count: number; avgReward: number; avgLatencyMs: number }>;
}

export class ExecutionMemory {
  private traces: ExecutionTrace[] = [];

  constructor(private maxTraces: number = 10_000) {}

  store(trace: ExecutionTrace): void {
    this.traces.push({
      ...trace,
      stateEmbedding: new Float32Array(trace.stateEmbedding),
    });
    if (this.traces.length > this.maxTraces) {
      this.traces = this.traces.slice(-this.maxTraces);
    }
  }

  storeBatch(traces: ExecutionTrace[]): void {
    for (const t of traces) this.store(t);
  }

  /** k-nearest traces by embedding similarity. */
  query(embedding: Float32Array, k: number = 5): ExecutionTrace[] {
    if (this.traces.length === 0) return [];
    return this.traces
      .map(t => ({ trace: t, sim: cosineSim(embedding, t.stateEmbedding) }))
      .sort((a, b) => b.sim - a.sim)
      .slice(0, k)
      .map(s => s.trace);
  }

  /**
   * Compute routing bias from past executions.
   * For each candidate node, accumulate similarity-weighted rewards from
   * past traces where that node was chosen. This biases the router toward
   * nodes that succeeded in similar situations.
   */
  getRoutingBias(
    embedding: Float32Array,
    nodeNames: string[],
    k: number = 10,
  ): Map<string, number> {
    const neighbors = this.query(embedding, k);
    const bias = new Map<string, number>();
    for (const name of nodeNames) bias.set(name, 0);

    for (const trace of neighbors) {
      const sim = cosineSim(embedding, trace.stateEmbedding);
      const current = bias.get(trace.chosenNode) ?? 0;
      // Weight by similarity × reward (reward < 0 reduces bias)
      bias.set(trace.chosenNode, current + sim * Math.max(-1, trace.reward));
    }
    return bias;
  }

  /** Clear old low-reward traces to prevent memory pollution. */
  prune(minReward: number = -0.5): number {
    const before = this.traces.length;
    this.traces = this.traces.filter(t => t.reward >= minReward);
    return before - this.traces.length;
  }

  getStats(): MemoryStats {
    const nodeStats: Record<string, { count: number; totalReward: number; totalLatency: number }> = {};
    let totalReward = 0;

    for (const trace of this.traces) {
      totalReward += trace.reward;
      nodeStats[trace.chosenNode] ??= { count: 0, totalReward: 0, totalLatency: 0 };
      nodeStats[trace.chosenNode].count++;
      nodeStats[trace.chosenNode].totalReward += trace.reward;
      nodeStats[trace.chosenNode].totalLatency += trace.latencyMs;
    }

    const result: Record<string, { count: number; avgReward: number; avgLatencyMs: number }> = {};
    for (const [name, s] of Object.entries(nodeStats)) {
      result[name] = {
        count: s.count,
        avgReward: s.totalReward / s.count,
        avgLatencyMs: Math.round(s.totalLatency / s.count),
      };
    }

    return {
      totalTraces: this.traces.length,
      avgReward: this.traces.length > 0 ? totalReward / this.traces.length : 0,
      nodeStats: result,
    };
  }
}
