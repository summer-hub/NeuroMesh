/**
 * Embedding model abstraction — pluggable backends.
 * - 'mock': Deterministic pseudo-random, zero dependencies (default, for testing)
 * - 'remote': Calls a local Python embedding server (http://127.0.0.1:9876)
 * - 'openai': Uses OpenAI embeddings API (requires OPENAI_API_KEY)
 */

export type EmbeddingBackend = 'mock' | 'remote' | 'openai';

export class EmbeddingModel {
  private model: any = null;
  readonly dim: number;
  private openaiClient: any = null;
  private remoteUrl: string;

  constructor(
    private modelName: string = 'text-embedding-3-small',
    private backend: EmbeddingBackend = 'remote',
    remoteUrl: string = 'http://127.0.0.1:9876',
  ) {
    this.remoteUrl = remoteUrl;
    if (backend === 'openai') {
      this.dim = modelName === 'text-embedding-3-large' ? 3072 : 1536;
    } else {
      this.dim = 2560; // Default: Qwen3-Embedding-4B, auto-overridden by remote /health
    }
  }

  async init(): Promise<void> {
    switch (this.backend) {
      case 'openai': {
        const { default: OpenAI } = await import('openai');
        this.openaiClient = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });
        break;
      }
      case 'remote': {
        // Check if server is reachable
        try {
          const res = await fetch(`${this.remoteUrl}/health`);
          const data: any = await res.json();
          this.dim = data.dim || 384;
        } catch (e) {
          console.warn(`⚠️  Embedding server not reachable at ${this.remoteUrl}`);
          console.warn('   Start it with: python scripts/embedding_server.py');
          console.warn('   Falling back to mock embeddings.');
          this.backend = 'mock';
          this.dim = 384;
        }
        break;
      }
      case 'mock':
      default:
        break;
    }
  }

  async encode(text: string): Promise<Float32Array> {
    switch (this.backend) {
      case 'openai':
        return this.#openaiEncode(text);
      case 'remote':
        return this.#remoteEncode(text);
      case 'mock':
      default:
        return this.#mockEncode(text);
    }
  }

  async encodeBatch(texts: string[]): Promise<Float32Array[]> {
    switch (this.backend) {
      case 'openai':
        return this.#openaiEncodeBatch(texts);
      case 'remote':
        return this.#remoteEncodeBatch(texts);
      case 'mock':
      default:
        return Promise.all(texts.map(t => this.encode(t)));
    }
  }

  // ---- Remote backend (local Python server) ----

  async #remoteEncode(text: string): Promise<Float32Array> {
    const res = await fetch(`${this.remoteUrl}/v1/embeddings`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ input: text }),
    });
    const data: any = await res.json();
    return new Float32Array(data.embedding);
  }

  async #remoteEncodeBatch(texts: string[]): Promise<Float32Array[]> {
    const res = await fetch(`${this.remoteUrl}/v1/embeddings`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ input: texts }),
    });
    const data: any = await res.json();
    return data.data.map((d: any) => new Float32Array(d.embedding));
  }

  // ---- OpenAI backend ----

  async #openaiEncode(text: string): Promise<Float32Array> {
    const response = await this.openaiClient.embeddings.create({
      model: this.modelName, input: text,
    });
    return new Float32Array(response.data[0].embedding);
  }

  async #openaiEncodeBatch(texts: string[]): Promise<Float32Array[]> {
    const response = await this.openaiClient.embeddings.create({
      model: this.modelName, input: texts,
    });
    return response.data.map((d: any) => new Float32Array(d.embedding));
  }

  // ---- Mock backend ----

  #mockEncode(text: string): Float32Array {
    const hash = this.#fnv1a(text);
    const arr = new Float32Array(this.dim);
    for (let i = 0; i < this.dim; i++) {
      arr[i] = Math.sin((hash * (i + 1)) * 0.001) * 0.5 + 0.5;
    }
    let norm = 0;
    for (let i = 0; i < this.dim; i++) norm += arr[i] * arr[i];
    norm = Math.sqrt(norm);
    for (let i = 0; i < this.dim; i++) arr[i] /= norm;
    return arr;
  }

  #fnv1a(s: string): number {
    let hash = 2166136261;
    for (let i = 0; i < s.length; i++) {
      hash ^= s.charCodeAt(i);
      hash = Math.imul(hash, 16777619);
    }
    return hash >>> 0;
  }
}
