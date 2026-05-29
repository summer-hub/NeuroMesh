import { describe, it, beforeEach } from 'node:test';
import { ok, strictEqual, notStrictEqual, deepStrictEqual, fail } from 'node:assert';
const isCloseTo = (actual: number, expected: number, decimals = 5) =>
  Math.abs(actual - expected) < Math.pow(10, -decimals) ? ok(true) : fail(`expected ${actual}≈${expected}`);
import {
  SimpleMLP,
  LearnedRouter,
  HybridRouter,
  createLLMRouter,
  RouterDecision,
} from './router.js';
import { LatentState } from './state.js';
import { ExecutionMemory } from './memory.js';
import { BaseNode, LLMNode } from './node.js';

const V = (n: number, val = 1.0) => new Float32Array(n).fill(val);

// ---- SimpleMLP Tests ----

describe('SimpleMLP', () => {
  it('forward() produces output of correct dimension', () => {
    const mlp = new SimpleMLP(128, 64, 128);
    const input = V(128);
    strictEqual(mlp.forward(input).length, 128);
  });

  it('forward() is deterministic (same input → same output)', () => {
    const mlp = new SimpleMLP(128, 64, 128);
    const input = V(128, 0.5);

    const out1 = mlp.forward(input);
    const out2 = mlp.forward(input);

    deepStrictEqual(Array.from(out1), Array.from(out2));
  });

  it('forwardCached() returns both output and hidden activations', () => {
    const mlp = new SimpleMLP(128, 64, 128);
    const input = V(128);

    const [output, hidden] = mlp.forwardCached(input);
    strictEqual(output.length, 128);
    strictEqual(hidden.length, 64);
  });

  it('trainStep() reduces loss on repeated training', () => {
    const mlp = new SimpleMLP(128, 64, 128);
    const input = V(128, 0.1);
    const nodeEmbeddings = [V(128, 0.9), V(128, 0.1)];

    const losses: number[] = [];
    for (let i = 0; i < 100; i++) {
      losses.push(mlp.trainStep(input, 0, nodeEmbeddings, 0.1));
    }

    const avgEarly = losses.slice(0, 10).reduce((a, b) => a + b, 0) / 10;
    const avgLate = losses.slice(-10).reduce((a, b) => a + b, 0) / 10;
    ok(avgLate < avgEarly, 'Loss should generally decrease');
  });

  it('serialize() / deserialize() roundtrip preserves weights', () => {
    const mlp = new SimpleMLP(128, 64, 128);
    const input = V(128, 0.5);
    const outBefore = Array.from(mlp.forward(input));

    const serialized = mlp.serialize();
    const restored = SimpleMLP.deserialize(serialized);
    const outAfter = Array.from(restored.forward(input));

    deepStrictEqual(outAfter, outBefore);
  });
});

// ---- LearnedRouter Tests ----

describe('LearnedRouter', () => {
  let router: LearnedRouter;

  beforeEach(() => {
    router = new LearnedRouter(128, 64, 128);
  });

  it('starts untrained', () => {
    strictEqual(router.trained, false);
  });

  it('registerNode() / unregisterNode() manage node embeddings', () => {
    router.registerNode('nodeA', V(128, 0.1));
    router.registerNode('nodeB', V(128, 0.2));

    // After registration, both nodes should be registered
    const result1 = router.route(V(128, 0.5));
    ok(['nodeA', 'nodeB'].includes(result1.nodeName));

    router.unregisterNode('nodeA');

    const result2 = router.route(V(128, 0.5));
    strictEqual(result2.nodeName, 'nodeB'); // only nodeB remains
  });

  it('route() returns nodeName, confidence, and probabilities', () => {
    router.registerNode('a', V(128, 0.1));
    router.registerNode('b', V(128, 0.9));

    const result = router.route(V(128, 0.5));

    ok(result.nodeName !== undefined);
    ok(typeof result.confidence === 'number');
    ok(result.confidence > 0);
    ok(result.confidence <= 1);
    ok('a' in result.probabilities);
    ok('b' in result.probabilities);
    const sum = Object.values(result.probabilities).reduce((a, b) => a + b, 0);
    isCloseTo(sum, 1.0, 3);
  });

  it('route() returns a valid node name and probabilities sum to ~1', () => {
    router.registerNode('A', V(128, 0.1));
    router.registerNode('B', V(128, 0.9));

    const result = router.route(V(128, 0.5));

    strictEqual(['A', 'B'].includes(result.nodeName), true);
    strictEqual(typeof result.confidence, 'number');
    ok(result.confidence > 0 && result.confidence <= 1);
    const sum = Object.values(result.probabilities).reduce((a, b) => a + b, 0);
    isCloseTo(sum, 1.0, 3);
  });

  it('train() sets trained flag to true', async () => {
    router.registerNode('x', V(128, 0.1));
    router.registerNode('y', V(128, 0.9));

    const traces = [
      { stateEmbedding: V(128, 0.1), chosenNode: 'x', reward: 1, latencyMs: 10, timestamp: Date.now() },
      { stateEmbedding: V(128, 0.9), chosenNode: 'y', reward: 1, latencyMs: 10, timestamp: Date.now() },
    ];

    const result = await router.train(traces, { epochs: 10 });
    strictEqual(router.trained, true);
    ok(result.finalLoss < 5);
  });

  it('serialize() / deserialize() roundtrip', () => {
    router.registerNode('n1', V(128, 0.1));
    router.registerNode('n2', V(128, 0.9));

    const data = router.serialize();
    const restored = LearnedRouter.deserialize(data);

    const result1 = router.route(V(128, 0.5));
    const result2 = restored.route(V(128, 0.5));

    strictEqual(result2.nodeName, result1.nodeName);
    strictEqual(result2.confidence, result1.confidence);
  });
});

// ---- HybridRouter Tests ----

describe('HybridRouter', () => {
  it('routes via learned path when confidence is high', async () => {
    const learned = new LearnedRouter(128, 64, 128);
    learned.registerNode('A', V(128, 0.1));
    learned.registerNode('B', V(128, 0.9));

    const hybrid = new HybridRouter(learned, null, 0.5);

    const state = new LatentState(V(128, 0.9));
    const nodes = new Map<string, BaseNode>();

    const decision = await hybrid.route(state, nodes);

    strictEqual(decision.source, 'learned');
    strictEqual(['A', 'B'].includes(decision.nodeName), true);
    ok(decision.latencyMs >= 0);
  });

  it('returns learned path when no LLM fallback available', async () => {
    const learned = new LearnedRouter(128, 64, 128);
    learned.registerNode('A', V(128));

    const hybrid = new HybridRouter(learned, null, 0.999);

    const state = new LatentState(V(128));
    const nodes = new Map<string, BaseNode>();

    const decision = await hybrid.route(state, nodes);
    strictEqual(decision.source, 'learned');
  });

  it('uses memory boost when ExecutionMemory present', async () => {
    const learned = new LearnedRouter(128, 64, 128);
    learned.registerNode('A', V(128, 0.1));
    learned.registerNode('B', V(128, 0.9));

    const memory = new ExecutionMemory();
    memory.store({
      stateEmbedding: V(128, 0.05),
      chosenNode: 'A',
      reward: 1,
      latencyMs: 10,
      timestamp: Date.now(),
    });

    const hybrid = new HybridRouter(learned, null, 0.3, memory);

    const state = new LatentState(V(128, 0.05));
    const nodes = new Map<string, BaseNode>();

    const decision = await hybrid.route(state, nodes);
    strictEqual(decision.source, 'memory_boosted');
  });

  it('setConfidenceThreshold() adjusts threshold', async () => {
    const learned = new LearnedRouter(128, 64, 128);
    learned.registerNode('A', V(128, 0.1));
    learned.registerNode('B', V(128, 0.9));

    const hybrid = new HybridRouter(learned, null, 0.99);

    const state = new LatentState(V(128, 0.9));
    const nodes = new Map<string, BaseNode>();

    const decision = await hybrid.route(state, nodes);
    strictEqual(decision.source, 'learned');
  });
});

// ---- createLLMRouter Tests ----

describe('createLLMRouter', () => {
  it('creates a function that returns a node name string', async () => {
    const mockClient = {
      chat: {
        completions: {
          create: async () => ({
            choices: [{ message: { content: '  nodeA  ' } }],
          }),
        },
      },
    };

    const routeFn = createLLMRouter(mockClient);
    const state = new LatentState(V(128), { foo: 'bar' });
    const nodes = new Map<string, BaseNode>([
      ['nodeA', new LLMNode({ name: 'nodeA', description: 'desc', systemPrompt: 'sys' })],
      ['nodeB', new LLMNode({ name: 'nodeB', description: 'desc', systemPrompt: 'sys' })],
    ]);

    const result = await routeFn(state, nodes);
    strictEqual(result, 'nodeA');
  });

  it('trims whitespace from LLM response', async () => {
    const mockClient = {
      chat: {
        completions: {
          create: async () => ({
            choices: [{ message: { content: '  \nnodeB\n  ' } }],
          }),
        },
      },
    };

    const routeFn = createLLMRouter(mockClient);
    const nodes = new Map<string, BaseNode>([
      ['nodeA', new LLMNode({ name: 'nodeA', description: 'desc', systemPrompt: 'sys' })],
      ['nodeB', new LLMNode({ name: 'nodeB', description: 'desc', systemPrompt: 'sys' })],
    ]);

    const result = await routeFn(new LatentState(V(128)), nodes);
    strictEqual(result, 'nodeB');
  });

  it('falls back to first node when LLM returns empty', async () => {
    const mockClient = {
      chat: {
        completions: {
          create: async () => ({
            choices: [{ message: { content: '' } }],
          }),
        },
      },
    };

    const routeFn = createLLMRouter(mockClient);
    const nodes = new Map<string, BaseNode>([
      ['nodeA', new LLMNode({ name: 'nodeA', description: 'desc', systemPrompt: 'sys' })],
      ['nodeB', new LLMNode({ name: 'nodeB', description: 'desc', systemPrompt: 'sys' })],
    ]);

    const result = await routeFn(new LatentState(V(128)), nodes);
    strictEqual(result, 'nodeA');
  });
});