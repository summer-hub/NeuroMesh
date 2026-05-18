/**
 * Proactive Monitor — background thread that watches the latent state
 * and detects patterns warranting proactive intervention.
 *
 * Unlike LangGraph's purely reactive execution, this enables the agent
 * to "speak first" when it detects high-value intervention opportunities.
 */

import { LatentState, LatentBus, cosineSim } from './state.js';
import { EmbeddingModel } from './embeddings.js';

export interface ProactiveSuggestion {
  suggestion: string;
  confidence: number;
  triggerChannel: string;
  timestamp: number;
}

export class ProactiveMonitor {
  private triggerEmbeddings: Array<{ embedding: Float32Array; label: string }> = [];
  private intervalId: ReturnType<typeof setInterval> | null = null;
  private latestSuggestion: ProactiveSuggestion | null = null;
  private currentState: LatentState | null = null;
  private currentBus: LatentBus | null = null;
  onInterrupt: ((s: ProactiveSuggestion) => void) | null = null;

  constructor(private encoder: EmbeddingModel) {}

  /** Register a pattern that should trigger proactive intervention. */
  async addTrigger(description: string): Promise<void> {
    const embedding = await this.encoder.encode(description);
    this.triggerEmbeddings.push({ embedding, label: description });
  }

  /** Start background monitoring loop. */
  start(intervalMs: number, state: LatentState, bus: LatentBus): void {
    this.currentState = state;
    this.currentBus = bus;
    this.intervalId = setInterval(() => {
      this.#tick();
    }, intervalMs);
  }

  stop(): void {
    if (this.intervalId) {
      clearInterval(this.intervalId);
      this.intervalId = null;
    }
  }

  getLatestSuggestion(): ProactiveSuggestion | null {
    const s = this.latestSuggestion;
    this.latestSuggestion = null; // Consume once
    return s;
  }

  /** Single monitoring tick: check current state against trigger patterns. */
  #tick(): void {
    if (!this.currentState || this.triggerEmbeddings.length === 0) return;

    const stateEmb = this.currentState.embedding;
    let bestSim = 0;
    let bestTrigger = '';

    for (const { embedding, label } of this.triggerEmbeddings) {
      const sim = cosineSim(stateEmb, embedding);
      if (sim > bestSim) {
        bestSim = sim;
        bestTrigger = label;
      }
    }

    // Threshold: cosine similarity > 0.7 suggests meaningful match
    if (bestSim > 0.7) {
      this.latestSuggestion = {
        suggestion: `Detected pattern: ${bestTrigger}`,
        confidence: bestSim,
        triggerChannel: bestTrigger,
        timestamp: Date.now(),
      };
      this.onInterrupt?.(this.latestSuggestion);
    }
  }
}
