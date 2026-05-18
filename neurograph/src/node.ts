/**
 * Node abstractions for the agent graph.
 *
 * Each node has a name, a description (used to generate its embedding),
 * and an execute method. Nodes communicate through the LatentBus, not
 * through text parsing of a shared state dict.
 */

import { LatentState, LatentBus } from './state.js';
import { EmbeddingModel } from './embeddings.js';
import type { LLMClient } from './llm.js';

export interface NodeResult {
  state: LatentState;
  bus: LatentBus;
  metadata?: Record<string, unknown>;
}

export type NodeType = 'llm' | 'tool' | 'decision' | 'custom';

export abstract class BaseNode {
  public embedding: Float32Array = new Float32Array(0);

  constructor(
    public readonly name: string,
    public readonly description: string,
    public readonly nodeType: NodeType = 'custom',
  ) {}

  abstract execute(state: LatentState, bus: LatentBus): Promise<NodeResult>;

  async initEmbedding(model: EmbeddingModel): Promise<void> {
    this.embedding = await model.encode(this.description);
  }
}

// ---- LLM Node ----

export interface LLMNodeConfig {
  name: string;
  description: string;
  systemPrompt: string;
  model?: string;
  temperature?: number;
}

export class LLMNode extends BaseNode {
  readonly systemPrompt: string;
  readonly temperature: number;
  private llmClient: LLMClient | null = null;

  constructor(config: LLMNodeConfig) {
    super(config.name, config.description, 'llm');
    this.systemPrompt = config.systemPrompt;
    this.temperature = config.temperature ?? 0.7;
  }

  setLLM(client: LLMClient): void { this.llmClient = client; }

  async execute(state: LatentState, bus: LatentBus): Promise<NodeResult> {
    const context = bus.snapshotForLLM();
    const stateText = JSON.stringify(state.fields, null, 2);

    let output: string;

    if (this.llmClient) {
      const result = await this.llmClient.chat([
        { role: 'system', content: this.systemPrompt },
        {
          role: 'user',
          content: `State:\n${stateText}\n\nLatent Context:\n${context}\n\nExecute "${this.name}". Output JSON.`,
        },
      ], { temperature: this.temperature, maxTokens: 512 });
      output = result.content;
    } else {
      output = JSON.stringify({ node: this.name, status: 'simulated', stateKeys: Object.keys(state.fields) });
    }

    state.fields[`${this.name}_output`] = output;
    state.fields.last_node = this.name;
    return { state, bus, metadata: { rawOutput: output } };
  }
}

// ---- Decision Node ----

export class DecisionNode extends BaseNode {
  constructor(
    name: string,
    description: string,
    private decisionFn: (state: LatentState, bus: LatentBus) => Promise<string>,
  ) {
    super(name, description, 'decision');
  }

  async execute(state: LatentState, bus: LatentBus): Promise<NodeResult> {
    const decision = await this.decisionFn(state, bus);
    state.fields[`${this.name}_decision`] = decision;
    state.fields.last_node = this.name;
    return { state, bus, metadata: { decision } };
  }
}

// ---- Tool Node ----

export class ToolNode extends BaseNode {
  constructor(
    name: string,
    description: string,
    private toolFn: (state: LatentState, bus: LatentBus) => Promise<unknown>,
  ) {
    super(name, description, 'tool');
  }

  async execute(state: LatentState, bus: LatentBus): Promise<NodeResult> {
    const result = await this.toolFn(state, bus);
    state.fields[`${this.name}_result`] = result;
    state.fields.last_node = this.name;
    return { state, bus, metadata: { result } };
  }
}
