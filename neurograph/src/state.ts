/**
 * Latent State system — replaces JSON/dict state passing with
 * embedding-based communication between agent nodes.
 *
 * Core insight: text serialization between nodes is the bottleneck.
 * A shared latent space allows O(1) similarity-based attention instead of
 * O(n) text parsing per node transition.
 */

export interface LatentStateSnapshot {
  embedding: number[];
  fields: Record<string, unknown>;
  version: number;
}

export class LatentState {
  constructor(
    public embedding: Float32Array,
    public fields: Record<string, unknown> = {},
    public history: Float32Array[] = [],
    public version: number = 0,
  ) {}

  update(newEmbedding: Float32Array, fieldsUpdate?: Record<string, unknown>): void {
    this.history.push(this.embedding);
    this.embedding = newEmbedding;
    this.version++;
    if (fieldsUpdate) Object.assign(this.fields, fieldsUpdate);
  }

  /** Compute the delta from previous state — useful for detecting transitions. */
  delta(): Float32Array {
    if (this.history.length === 0) return new Float32Array(this.embedding.length);
    const prev = this.history[this.history.length - 1];
    const result = new Float32Array(this.embedding.length);
    for (let i = 0; i < this.embedding.length; i++) result[i] = this.embedding[i] - prev[i];
    return result;
  }

  snapshot(): LatentStateSnapshot {
    return {
      embedding: Array.from(this.embedding),
      fields: { ...this.fields },
      version: this.version,
    };
  }

  static fromSnapshot(snap: LatentStateSnapshot): LatentState {
    return new LatentState(new Float32Array(snap.embedding), snap.fields, [], snap.version);
  }

  clone(): LatentState {
    return new LatentState(
      new Float32Array(this.embedding),
      { ...this.fields },
      this.history.map(h => new Float32Array(h)),
      this.version,
    );
  }
}

// ---- Latent Bus ----

export interface ChannelMatch {
  channel: string;
  similarity: number;
  embedding: Float32Array;
}

export interface BroadcastEntry {
  channel: string;
  embedding: Float32Array;
  metadata: Record<string, unknown>;
  timestamp: number;
}

export class LatentBus {
  private channels = new Map<string, Float32Array>();
  private history: BroadcastEntry[] = [];

  broadcast(channel: string, embedding: Float32Array, metadata?: Record<string, unknown>): void {
    this.channels.set(channel, embedding);
    this.history.push({
      channel,
      embedding: new Float32Array(embedding),
      metadata: metadata || {},
      timestamp: Date.now(),
    });
  }

  read(channel: string): Float32Array | undefined {
    return this.channels.get(channel);
  }

  /**
   * Cross-attention over channels.
   * Instead of parsing JSON to find relevant state, nodes attend to the
   * latent space directly via cosine similarity.
   */
  attend(query: Float32Array, topK: number = 3): ChannelMatch[] {
    const entries = Array.from(this.channels.entries());
    if (entries.length === 0) return [];
    return entries
      .map(([channel, emb]) => ({
        channel,
        similarity: cosineSim(query, emb),
        embedding: emb,
      }))
      .sort((a, b) => b.similarity - a.similarity)
      .slice(0, topK);
  }

  /** Bridge to LLM: text summary of the latent space state. */
  snapshotForLLM(): string {
    const lines = ['[LatentBus]'];
    for (const [channel, emb] of this.channels) {
      const norm = Math.sqrt(emb.reduce((s, v) => s + v * v, 0));
      const top5 = Array.from(emb.slice(0, 5)).map(v => v.toFixed(3)).join(', ');
      lines.push(`  [${channel}] norm=${norm.toFixed(3)} top5=[${top5}...]`);
    }
    return lines.join('\n');
  }

  clear(): void {
    this.channels.clear();
    this.history = [];
  }
}

// ---- Vector Math Utilities ----

export function cosineSim(a: Float32Array, b: Float32Array): number {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / (Math.sqrt(na) * Math.sqrt(nb) + 1e-8);
}

export function dotProduct(a: Float32Array, b: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
  return sum;
}

export function vecNorm(v: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < v.length; i++) sum += v[i] * v[i];
  return Math.sqrt(sum);
}

export function normalize(v: Float32Array): Float32Array {
  const n = vecNorm(v);
  const r = new Float32Array(v.length);
  for (let i = 0; i < v.length; i++) r[i] = v[i] / (n + 1e-8);
  return r;
}

export function softmax(scores: Float32Array): Float32Array {
  const maxVal = Math.max(...scores);
  const expScores = new Float32Array(scores.length);
  let sum = 0;
  for (let i = 0; i < scores.length; i++) {
    expScores[i] = Math.exp(scores[i] - maxVal);
    sum += expScores[i];
  }
  const result = new Float32Array(scores.length);
  for (let i = 0; i < scores.length; i++) result[i] = expScores[i] / sum;
  return result;
}
