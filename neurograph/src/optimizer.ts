/**
 * Graph Optimizer — self-improving topology via execution trace analysis.
 *
 * After N executions, analyzes patterns to suggest:
 *   1. Node pruning (high failure rate)
 *   2. Edge re-weighting (which transitions work best)
 *   3. New virtual nodes (detected subgraph patterns that could be fused)
 *
 * This replaces manual prompt/debug cycles with data-driven graph evolution.
 */

import { ExecutionMemory, ExecutionTrace, MemoryStats } from './memory.js';

export interface OptimizationSuggestion {
  type: 'prune' | 'reweight' | 'fuse' | 'add_edge';
  description: string;
  confidence: number;
  evidence: string[];
  suggestedAction: string;
}

export class GraphOptimizer {
  private baselineStats: MemoryStats | null = null;

  constructor(
    private llmCallFn: ((prompt: string) => Promise<string>) | null = null,
  ) {}

  setLLM(fn: (prompt: string) => Promise<string>): void {
    this.llmCallFn = fn;
  }

  /** Take a baseline snapshot for comparison. */
  takeBaseline(memory: ExecutionMemory): void {
    this.baselineStats = memory.getStats();
  }

  /**
   * Analyze execution traces and suggest graph improvements.
   * Can work with or without LLM (LLM gives richer suggestions).
   */
  async analyze(memory: ExecutionMemory): Promise<OptimizationSuggestion[]> {
    const stats = memory.getStats();
    const suggestions: OptimizationSuggestion[] = [];

    // Rule-based analysis (always runs, zero cost)
    for (const [nodeName, nodeStats] of Object.entries(stats.nodeStats)) {
      // Prune suggestion: node with high failure rate
      if (nodeStats.count >= 5 && nodeStats.avgReward < -0.3) {
        suggestions.push({
          type: 'prune',
          description: `Node "${nodeName}" has low avg reward (${nodeStats.avgReward.toFixed(2)}) over ${nodeStats.count} executions`,
          confidence: Math.min(0.9, Math.abs(nodeStats.avgReward)),
          evidence: [
            `Avg reward: ${nodeStats.avgReward.toFixed(3)}`,
            `Executions: ${nodeStats.count}`,
            `Avg latency: ${nodeStats.avgLatencyMs}ms`,
          ],
          suggestedAction: `Consider removing or redesigning node "${nodeName}"`,
        });
      }

      // High latency warning
      if (nodeStats.count >= 3 && nodeStats.avgLatencyMs > 5000) {
        suggestions.push({
          type: 'reweight',
          description: `Node "${nodeName}" is slow (avg ${nodeStats.avgLatencyMs}ms)`,
          confidence: 0.7,
          evidence: [`Avg latency: ${nodeStats.avgLatencyMs}ms`],
          suggestedAction: `Consider adding a fast-path or caching for "${nodeName}"`,
        });
      }
    }

    // Compare with baseline
    if (this.baselineStats) {
      const degradation = this.baselineStats.avgReward - stats.avgReward;
      if (degradation > 0.2) {
        suggestions.push({
          type: 'reweight',
          description: `Performance degraded by ${degradation.toFixed(2)} compared to baseline`,
          confidence: 0.85,
          evidence: [
            `Baseline avg reward: ${this.baselineStats.avgReward.toFixed(3)}`,
            `Current avg reward: ${stats.avgReward.toFixed(3)}`,
          ],
          suggestedAction: 'Consider rolling back recent graph changes',
        });
      }
    }

    // LLM-based deep analysis (if available)
    if (this.llmCallFn) {
      try {
        const llmSuggestions = await this.#llmDeepAnalyze(stats);
        suggestions.push(...llmSuggestions);
      } catch {
        // LLM analysis is best-effort
      }
    }

    return suggestions.sort((a, b) => b.confidence - a.confidence);
  }

  async #llmDeepAnalyze(stats: MemoryStats): Promise<OptimizationSuggestion[]> {
    if (!this.llmCallFn) return [];

    const prompt = `Analyze these agent execution statistics and suggest graph topology improvements:

${JSON.stringify(stats, null, 2)}

Output a JSON array of suggestions, each with:
- type: "prune" | "reweight" | "fuse" | "add_edge"
- description: what's wrong
- suggestedAction: what to do
- confidence: 0-1

Return ONLY the JSON array, no other text.`;

    const response = await this.llmCallFn(prompt);
    try {
      const parsed = JSON.parse(response);
      return Array.isArray(parsed) ? parsed : [];
    } catch {
      return [];
    }
  }
}
