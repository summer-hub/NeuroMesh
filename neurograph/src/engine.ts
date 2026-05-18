import { LatentState, LatentBus } from './state.js';
import { EmbeddingModel } from './embeddings.js';
import { BaseNode, NodeResult } from './node.js';
import { LearnedRouter, HybridRouter, RouterDecision, LLMRouteFn } from './router.js';
import { ExecutionMemory } from './memory.js';
import { ProactiveMonitor, ProactiveSuggestion } from './monitor.js';

export interface EngineConfig {
  maxSteps: number;
  confidenceThreshold: number;
  enableMonitor: boolean;
  monitorIntervalMs: number;
  collectTraces: boolean;
}

const DEFAULT_CONFIG: EngineConfig = {
  maxSteps: 20,
  confidenceThreshold: 0.7,
  enableMonitor: false,
  monitorIntervalMs: 500,
  collectTraces: true,
};

export interface StepRecord {
  step: number;
  nodeName: string;
  routingDecision: RouterDecision;
  result: NodeResult;
  timestamp: number;
}

export interface EngineResult {
  finalState: LatentState;
  steps: StepRecord[];
  totalLatencyMs: number;
  proactiveInterrupts: ProactiveSuggestion[];
}

export class NeuroGraphEngine {
  private nodes = new Map<string, BaseNode>();
  readonly learnedRouter: LearnedRouter;
  readonly hybridRouter: HybridRouter;
  readonly memory: ExecutionMemory;
  readonly encoder: EmbeddingModel;
  readonly monitor: ProactiveMonitor;
  private config: EngineConfig;
  private proactiveSuggestions: ProactiveSuggestion[] = [];

  constructor(encoder: EmbeddingModel, config: Partial<EngineConfig> = {}) {
    this.encoder = encoder;
    this.config = { ...DEFAULT_CONFIG, ...config };
    this.memory = new ExecutionMemory();
    this.monitor = new ProactiveMonitor(encoder);
    this.learnedRouter = new LearnedRouter(encoder.dim);
    this.hybridRouter = new HybridRouter(
      this.learnedRouter,
      null,
      this.config.confidenceThreshold,
      this.memory,
    );
  }

  async registerNode(node: BaseNode): Promise<void> {
    await node.initEmbedding(this.encoder);
    this.nodes.set(node.name, node);
    this.learnedRouter.registerNode(node.name, node.embedding);
  }

  unregisterNode(name: string): void {
    this.nodes.delete(name);
    this.learnedRouter.unregisterNode(name);
  }

  setLLMRouter(fn: LLMRouteFn): void {
    this.hybridRouter.setLLMRouteFn(fn);
  }

  enableMonitor(onInterrupt?: (s: ProactiveSuggestion) => void): void {
    this.config.enableMonitor = true;
    this.monitor.onInterrupt = onInterrupt ?? (s => { this.proactiveSuggestions.push(s); });
  }

  // ---- Execution loop ----

  async run(input: string, goal?: string): Promise<EngineResult> {
    const t0 = performance.now();
    const steps: StepRecord[] = [];
    this.proactiveSuggestions = [];

    const initialEmbedding = await this.encoder.encode(input);
    const goalEmbedding = goal ? await this.encoder.encode(goal) : undefined;

    let state = new LatentState(initialEmbedding, {
      input,
      goal: goal || '',
      last_node: '',
    });

    const bus = new LatentBus();
    bus.broadcast('input', initialEmbedding, { text: input });
    if (goalEmbedding) bus.broadcast('goal', goalEmbedding, { text: goal });

    if (this.config.enableMonitor) {
      this.monitor.start(this.config.monitorIntervalMs, state, bus);
    }

    for (let step = 0; step < this.config.maxSteps; step++) {
      if (this.config.enableMonitor) {
        const interrupt = this.monitor.getLatestSuggestion();
        if (interrupt && interrupt.confidence > 0.8) {
          this.proactiveSuggestions.push(interrupt);
          state.fields.proactive_suggestion = interrupt.suggestion;
        }
      }

      const decision = await this.hybridRouter.route(state, this.nodes);
      const nextNode = this.nodes.get(decision.nodeName);

      if (!nextNode) {
        steps.push({
          step, nodeName: decision.nodeName, routingDecision: decision,
          result: { state, bus, metadata: { error: `Unknown node: ${decision.nodeName}` } },
          timestamp: Date.now(),
        });
        break;
      }

      const result = await nextNode.execute(state, bus);

      // Build ROUTING summary from the RESULT (just-executed node's output).
      // Use result.state.fields which has the fresh output, NOT state.fields (stale).
      const resultFields = result.state.fields;
      let criticVerdict = '';
      if (resultFields.critic_output) {
        const raw = String(resultFields.critic_output).toLowerCase();
        criticVerdict = raw.includes('accept') ? 'accept' : raw.includes('revise') ? 'revise' : raw.slice(0, 40);
      }

      // Build routing summary matching training trace format EXACTLY.
      // Training uses input="various" as a constant placeholder.
      const routingSummary: Record<string, unknown> = {
        last_node: nextNode.name,
        input: 'various',
      };
      if (nextNode.name === 'researcher' && resultFields.researcher_output) {
        routingSummary.researcher_output = String(resultFields.researcher_output).slice(0, 60);
      } else if (nextNode.name === 'writer' && resultFields.writer_output) {
        routingSummary.writer_output = String(resultFields.writer_output).slice(0, 60);
      } else if (nextNode.name === 'critic' && criticVerdict) {
        routingSummary.critic_output = criticVerdict;
      } else if (nextNode.name === 'end') {
        routingSummary.critic_output = 'accept'; // Terminal state
      }
      const routingEmbedding = await this.encoder.encode(JSON.stringify(routingSummary));
      state.update(routingEmbedding, resultFields);
      bus.broadcast(nextNode.name, routingEmbedding, result.metadata || {});

      steps.push({
        step, nodeName: nextNode.name,
        routingDecision: decision, result, timestamp: Date.now(),
      });

      if (this.config.collectTraces) {
        this.memory.store({
          stateEmbedding: new Float32Array(
            state.history.length > 0
              ? state.history[state.history.length - 1]
              : state.embedding,
          ),
          chosenNode: nextNode.name,
          reward: 0,
          latencyMs: decision.latencyMs,
          timestamp: Date.now(),
          metadata: { step, routingSource: decision.source },
        });
      }

      if (nextNode.name === 'end' || result.metadata?.terminated) break;
    }

    if (this.config.enableMonitor) this.monitor.stop();

    return {
      finalState: state,
      steps,
      totalLatencyMs: performance.now() - t0,
      proactiveInterrupts: this.proactiveSuggestions,
    };
  }

  async trainRouter(epochs = 50, learningRate = 0.01): Promise<{ finalLoss: number }> {
    const allTraces = this.memory.query(
      new Float32Array(this.encoder.dim),
      10_000,
    );
    const positiveTraces = allTraces.filter(t => t.reward > 0);
    const trainingData = positiveTraces.length > 0 ? positiveTraces : allTraces;
    return this.learnedRouter.train(trainingData, { epochs, learningRate });
  }

  rewardLastTraces(n: number, reward: number): void {
    const allTraces = this.memory.query(
      new Float32Array(this.encoder.dim),
      10_000,
    );
    for (const trace of allTraces.slice(-n)) {
      this.memory.store({ ...trace, reward });
    }
  }

  getNodes(): Map<string, BaseNode> { return this.nodes; }

  getStats() {
    return {
      nodes: Array.from(this.nodes.keys()),
      memory: this.memory.getStats(),
      routerTrained: this.learnedRouter.trained,
    };
  }
}
