import { describe, it, beforeEach } from 'node:test';
import { ok, strictEqual, notStrictEqual, deepStrictEqual, fail } from 'node:assert';
const isCloseTo = (actual: number, expected: number, decimals = 5) =>
  Math.abs(actual - expected) < Math.pow(10, -decimals) ? ok(true) : fail(`expected ${actual}≈${expected}`);
import {
  cosineSim,
  dotProduct,
  vecNorm,
  normalize,
  softmax,
  LatentState,
  LatentBus,
} from './state.js';

const V = (n: number, fill = 1.0) => new Float32Array(n).fill(fill);

// ---- Vector Math Tests ----

describe('vector math', () => {
  describe('cosineSim', () => {
    it('returns 1 for identical unit vectors', () => {
      const a = normalize(new Float32Array([1, 0, 0]));
      const b = normalize(new Float32Array([1, 0, 0]));
      isCloseTo(cosineSim(a, b), 1.0, 5);
    });

    it('returns 0 for orthogonal vectors', () => {
      const a = normalize(new Float32Array([1, 0, 0]));
      const b = normalize(new Float32Array([0, 1, 0]));
      isCloseTo(cosineSim(a, b), 0.0, 5);
    });

    it('returns -1 for opposite unit vectors', () => {
      const a = normalize(new Float32Array([1, 0, 0]));
      const b = normalize(new Float32Array([-1, 0, 0]));
      isCloseTo(cosineSim(a, b), -1.0, 5);
    });

    it('handles zero vectors', () => {
      const a = new Float32Array([0, 0, 0]);
      const b = new Float32Array([1, 2, 3]);
      isCloseTo(cosineSim(a, b), 0.0, 5);
    });

    it('returns correct similarity for non-unit vectors', () => {
      const a = new Float32Array([1, 2, 3]);
      const b = new Float32Array([2, 4, 6]);
      isCloseTo(cosineSim(a, b), 1.0, 3);
    });
  });

  describe('dotProduct', () => {
    it('computes basic dot product', () => {
      strictEqual(dotProduct(new Float32Array([1, 2, 3]), new Float32Array([4, 5, 6])), 32);
    });

    it('returns 0 for orthogonal vectors', () => {
      strictEqual(dotProduct(new Float32Array([1, 0, 0]), new Float32Array([0, 2, 0])), 0);
    });

    it('handles empty vectors', () => {
      strictEqual(dotProduct(new Float32Array([]), new Float32Array([])), 0);
    });
  });

  describe('vecNorm', () => {
    it('returns sqrt(sum(v^2))', () => {
      isCloseTo(vecNorm(new Float32Array([3, 4])), 5.0, 5);
    });

    it('returns 0 for zero vector', () => {
      isCloseTo(vecNorm(new Float32Array([0, 0, 0])), 0.0, 5);
    });

    it('returns 1 for unit vector', () => {
      isCloseTo(vecNorm(normalize(new Float32Array([1, 2, 3]))), 1.0, 5);
    });
  });

  describe('normalize', () => {
    it('produces unit vectors', () => {
      const v = new Float32Array([3, 4]);
      isCloseTo(vecNorm(normalize(v)), 1.0, 5);
    });

    it('handles zero vector gracefully', () => {
      const v = new Float32Array([0, 0]);
      isCloseTo(vecNorm(normalize(v)), 0.0, 5);
    });
  });

  describe('softmax', () => {
    it('sums to 1', () => {
      const scores = new Float32Array([1.0, 2.0, 3.0]);
      const result = softmax(scores);
      const sum = Array.from(result).reduce((a, b) => a + b, 0);
      isCloseTo(sum, 1.0, 5);
    });

    it('all positive for positive inputs', () => {
      const scores = new Float32Array([1.0, 2.0, 3.0]);
      const result = softmax(scores);
      for (const v of result) ok(v > 0);
    });

    it('gives highest probability to max score', () => {
      const scores = new Float32Array([1.0, 5.0, 2.0]);
      const result = softmax(scores);
      const maxIdx = Array.from(result).indexOf(Math.max(...result));
      strictEqual(maxIdx, 1);
    });

    it('is shift-invariant (numerically stable)', () => {
      const scores1 = new Float32Array([1000, 1001, 1002]);
      const scores2 = new Float32Array([-2, -1, 0]);
      const r1 = softmax(scores1);
      const r2 = softmax(scores2);
      strictEqual(Array.from(r1).indexOf(Math.max(...r1)), 2);
      strictEqual(Array.from(r2).indexOf(Math.max(...r2)), 2);
    });
  });
});

// ---- LatentState Tests ----

describe('LatentState', () => {
  it('initializes with given embedding and empty fields', () => {
    const emb = V(128);
    const state = new LatentState(emb);
    strictEqual(state.embedding, emb);
    deepStrictEqual(state.fields, {});
    strictEqual(state.version, 0);
    strictEqual(state.history.length, 0);
  });

  it('update() advances version and preserves history', () => {
    const emb1 = V(128, 1);
    const emb2 = V(128, 2);
    const state = new LatentState(emb1);

    state.update(emb2, { foo: 'bar' });

    strictEqual(state.version, 1);
    strictEqual(state.embedding, emb2);
    strictEqual(state.fields.foo, 'bar');
    strictEqual(state.history.length, 1);
    strictEqual(state.history[0], emb1);
  });

  it('delta() computes embedding change', () => {
    const emb1 = new Float32Array([1, 2, 3]);
    const emb2 = new Float32Array([4, 5, 6]);
    const state = new LatentState(emb1);
    state.update(emb2);

    const delta = state.delta();
    deepStrictEqual(Array.from(delta), [3, 3, 3]);
  });

  it('delta() returns zero vector when no history', () => {
    const state = new LatentState(V(10));
    deepStrictEqual(Array.from(state.delta()), Array.from(new Float32Array(10)));
  });

  it('snapshot() / fromSnapshot() roundtrip', () => {
    const emb = V(128, 0.5);
    const state = new LatentState(emb, { key: 'value' });
    state.update(V(128, 0.9), { extra: 42 });

    const snap = state.snapshot();
    const restored = LatentState.fromSnapshot(snap);

    deepStrictEqual(Array.from(restored.embedding), Array.from(V(128, 0.9)));
    deepStrictEqual(restored.fields, { key: 'value', extra: 42 });
    strictEqual(restored.version, 1);
  });

  it('clone() produces independent copy', () => {
    const state = new LatentState(V(64, 1), { a: 1 });
    state.update(V(64, 2), { b: 2 });

    const clone = state.clone();
    notStrictEqual(clone.embedding, state.embedding);
    deepStrictEqual(Array.from(clone.embedding), Array.from(state.embedding));
    deepStrictEqual(clone.fields, state.fields);
    strictEqual(clone.version, state.version);
    strictEqual(clone.history.length, 1);
  });
});

// ---- LatentBus Tests ----

describe('LatentBus', () => {
  let bus: LatentBus;

  beforeEach(() => {
    bus = new LatentBus();
  });

  it('broadcast() / read() basic roundtrip', () => {
    const emb = V(128, 0.5);
    bus.broadcast('chan1', emb, { meta: 1 });

    const read = bus.read('chan1');
    ok(read !== undefined);
    deepStrictEqual(Array.from(read!), Array.from(emb));
  });

  it('read() returns undefined for unknown channel', () => {
    strictEqual(bus.read('nonexistent'), undefined);
  });

  it('attend() returns top-K channels by cosine similarity', () => {
    bus.broadcast('a', new Float32Array([1, 0, 0]));
    bus.broadcast('b', new Float32Array([0, 1, 0]));
    bus.broadcast('c', new Float32Array([-1, 0, 0]));

    // query=[0.9,0.1,0] normalized: cos(a)=0.994 > cos(b)=0.110 > cos(c)=-0.994
    const query = normalize(new Float32Array([0.9, 0.1, 0]));
    const matches = bus.attend(query, 2);

    strictEqual(matches.length, 2);
    strictEqual(matches[0].channel, 'a'); // most similar
    strictEqual(matches[1].channel, 'b'); // second most similar
  });

  it('attend() returns empty array when no channels', () => {
    strictEqual(bus.attend(V(128), 3).length, 0);
  });

  it('attend() handles k larger than channel count', () => {
    bus.broadcast('x', V(128, 1));
    strictEqual(bus.attend(V(128, 1), 10).length, 1);
  });

  it('snapshotForLLM() formats channels', () => {
    bus.broadcast('test', new Float32Array([1, 2, 3, 4, 5]));
    const output = bus.snapshotForLLM();

    ok(output.includes('[LatentBus]'));
    ok(output.includes('[test]'));
    ok(output.includes('norm='));
    ok(output.includes('top5='));
  });

  it('clear() removes all channels and history', () => {
    bus.broadcast('a', V(64));
    bus.broadcast('b', V(64));
    bus.clear();

    strictEqual(bus.read('a'), undefined);
    strictEqual(bus.read('b'), undefined);
  });
});