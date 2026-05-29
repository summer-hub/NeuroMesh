import { describe, it, beforeEach } from 'node:test';
import { ok, strictEqual, deepStrictEqual, fail } from 'node:assert';
const isCloseTo = (actual: number, expected: number, decimals = 5) =>
  Math.abs(actual - expected) < Math.pow(10, -decimals) ? ok(true) : fail(`expected ${actual}≈${expected}`);
import { ExecutionMemory, ExecutionTrace } from './memory.js';

const V = (n: number, val = 1.0) => new Float32Array(n).fill(val);

// ---- ExecutionMemory Tests ----

describe('ExecutionMemory', () => {
  let memory: ExecutionMemory;

  beforeEach(() => {
    memory = new ExecutionMemory(1000);
  });

  describe('store()', () => {
    it('stores a trace and copies the embedding', () => {
      const emb = V(128, 0.5);
      memory.store({ stateEmbedding: emb, chosenNode: 'A', reward: 1, latencyMs: 10, timestamp: Date.now() });
      strictEqual(memory.query(V(128), 1).length, 1);
    });

    it('does not store a reference to the original embedding', () => {
      const emb = V(128, 0.5);
      memory.store({ stateEmbedding: emb, chosenNode: 'A', reward: 1, latencyMs: 10, timestamp: Date.now() });
      emb[0] = 999;
      strictEqual(memory.query(V(128), 1)[0].stateEmbedding[0], 0.5);
    });

    it('enforces maxTraces limit (FIFO eviction)', () => {
      const smallMem = new ExecutionMemory(3);
      for (let i = 0; i < 5; i++) {
        smallMem.store({
          stateEmbedding: V(128, i * 0.1),
          chosenNode: `node${i}`,
          reward: 1,
          latencyMs: 10,
          timestamp: Date.now(),
        });
      }
      strictEqual(smallMem.getStats().totalTraces, 3);
    });
  });

  describe('storeBatch()', () => {
    it('stores multiple traces', () => {
      const traces: ExecutionTrace[] = [
        { stateEmbedding: V(128, 0.1), chosenNode: 'A', reward: 1, latencyMs: 10, timestamp: Date.now() },
        { stateEmbedding: V(128, 0.2), chosenNode: 'B', reward: 0.5, latencyMs: 20, timestamp: Date.now() },
        { stateEmbedding: V(128, 0.3), chosenNode: 'A', reward: 1, latencyMs: 30, timestamp: Date.now() },
      ];
      memory.storeBatch(traces);
      strictEqual(memory.getStats().totalTraces, 3);
    });
  });

  describe('query()', () => {
    it('returns empty array when no traces stored', () => {
      strictEqual(memory.query(V(128), 5).length, 0);
    });

    it('returns k-nearest traces by cosine similarity', () => {
      memory.store({ stateEmbedding: new Float32Array([1, 0, 0]), chosenNode: 'A', reward: 1, latencyMs: 10, timestamp: Date.now() });
      memory.store({ stateEmbedding: new Float32Array([0, 1, 0]), chosenNode: 'B', reward: 1, latencyMs: 10, timestamp: Date.now() });
      memory.store({ stateEmbedding: new Float32Array([0, 0, 1]), chosenNode: 'C', reward: 1, latencyMs: 10, timestamp: Date.now() });

      const results = memory.query(new Float32Array([0.9, 0.1, 0]), 2);
      strictEqual(results.length, 2);
      strictEqual(results[0].chosenNode, 'A');
    });

    it('returns fewer results when fewer than k traces exist', () => {
      memory.store({ stateEmbedding: V(128), chosenNode: 'A', reward: 1, latencyMs: 10, timestamp: Date.now() });
      strictEqual(memory.query(V(128), 10).length, 1);
    });

    it('handles k=0 gracefully', () => {
      memory.store({ stateEmbedding: V(128), chosenNode: 'A', reward: 1, latencyMs: 10, timestamp: Date.now() });
      strictEqual(memory.query(V(128), 0).length, 0);
    });
  });

  describe('getRoutingBias()', () => {
    it('returns zero bias for all nodes when no traces', () => {
      const bias = memory.getRoutingBias(V(128), ['A', 'B', 'C']);
      strictEqual(bias.get('A'), 0);
      strictEqual(bias.get('B'), 0);
      strictEqual(bias.get('C'), 0);
    });

    it('returns positive bias for nodes with high-reward similar traces', () => {
      memory.store({ stateEmbedding: V(128, 0.1), chosenNode: 'A', reward: 1, latencyMs: 10, timestamp: Date.now() });
      const bias = memory.getRoutingBias(V(128, 0.1), ['A', 'B', 'C'], 10);
      ok((bias.get('A') ?? 0) > 0);
    });

    it('returns negative bias for nodes with negative-reward traces', () => {
      memory.store({ stateEmbedding: V(128, 0.1), chosenNode: 'B', reward: -1, latencyMs: 10, timestamp: Date.now() });
      const bias = memory.getRoutingBias(V(128, 0.1), ['A', 'B', 'C'], 10);
      ok((bias.get('B') ?? 0) < 0);
    });

    it('ignores nodes not in nodeNames list', () => {
      // Store a trace for node A with reward 1
      memory.store({ stateEmbedding: new Float32Array([1,0,0,0,0,0,0,0]), chosenNode: 'A', reward: 1, latencyMs: 10, timestamp: Date.now() });
      // Query with a very different embedding (almost orthogonal to [1,0,0,...])
      const bias = memory.getRoutingBias(new Float32Array([0,1,0,0,0,0,0,0]), ['X', 'Y', 'Z'], 10);
      ok(Array.from(bias.values()).every(v => v === 0));
    });

    it('accumulates from multiple traces', () => {
      memory.store({ stateEmbedding: V(128, 0.1), chosenNode: 'A', reward: 1, latencyMs: 10, timestamp: Date.now() });
      memory.store({ stateEmbedding: V(128, 0.1), chosenNode: 'A', reward: 1, latencyMs: 10, timestamp: Date.now() });
      const bias = memory.getRoutingBias(V(128, 0.1), ['A', 'B'], 10);
      ok((bias.get('A') ?? 0) > 0);
    });
  });

  describe('prune()', () => {
    it('removes traces with reward below threshold', () => {
      memory.store({ stateEmbedding: V(128, 0.1), chosenNode: 'A', reward: 1, latencyMs: 10, timestamp: Date.now() });
      memory.store({ stateEmbedding: V(128, 0.2), chosenNode: 'B', reward: -0.6, latencyMs: 10, timestamp: Date.now() });
      memory.store({ stateEmbedding: V(128, 0.3), chosenNode: 'C', reward: -0.4, latencyMs: 10, timestamp: Date.now() });

      // prune(-0.5) removes traces with reward < -0.5, so only B is removed
      const pruned = memory.prune(-0.5);
      strictEqual(pruned, 1);
      strictEqual(memory.getStats().totalTraces, 2);
    });

    it('returns 0 when no traces pruned', () => {
      memory.store({ stateEmbedding: V(128), chosenNode: 'A', reward: 1, latencyMs: 10, timestamp: Date.now() });
      strictEqual(memory.prune(-0.5), 0);
    });
  });

  describe('getStats()', () => {
    it('returns correct totals for stored traces', () => {
      memory.store({ stateEmbedding: V(128, 0.1), chosenNode: 'A', reward: 1, latencyMs: 10, timestamp: Date.now() });
      memory.store({ stateEmbedding: V(128, 0.2), chosenNode: 'A', reward: 0.5, latencyMs: 20, timestamp: Date.now() });
      memory.store({ stateEmbedding: V(128, 0.3), chosenNode: 'B', reward: 0, latencyMs: 30, timestamp: Date.now() });

      const stats = memory.getStats();
      strictEqual(stats.totalTraces, 3);
      isCloseTo(stats.avgReward, 0.5, 2);
      strictEqual(stats.nodeStats['A'].count, 2);
      isCloseTo(stats.nodeStats['A'].avgReward, 0.75, 2);
      strictEqual(stats.nodeStats['A'].avgLatencyMs, 15);
      strictEqual(stats.nodeStats['B'].count, 1);
      strictEqual(stats.nodeStats['B'].avgReward, 0);
    });

    it('returns zero stats when empty', () => {
      const stats = memory.getStats();
      strictEqual(stats.totalTraces, 0);
      strictEqual(stats.avgReward, 0);
      deepStrictEqual(stats.nodeStats, {});
    });
  });
});