/**
 * Checkpoint persistence — solves the "no checkpoint" limitation.
 *
 * Usage:
 *   const checkpointer = new FileCheckpointer('./checkpoints');
 *   await checkpointer.save('thread-1', state, steps);
 *   const { state, steps } = await checkpointer.load('thread-1');
 */

import * as fs from 'node:fs';
import * as path from 'node:path';
import { LatentState, LatentStateSnapshot } from './state.js';
import { StepRecord } from './engine.js';

export interface CheckpointData {
  threadId: string;
  state: LatentStateSnapshot;
  steps: Array<{
    step: number;
    nodeName: string;
    timestamp: number;
  }>;
  version: number;
  createdAt: string;
}

export interface Checkpointer {
  save(threadId: string, state: LatentState, steps: StepRecord[]): Promise<void>;
  load(threadId: string): Promise<CheckpointData | null>;
  list(): Promise<string[]>;
  delete(threadId: string): Promise<void>;
}

/**
 * File-based checkpointer — stores snapshots as JSON files.
 * For production, replace with SQLite or Postgres backend.
 */
export class FileCheckpointer implements Checkpointer {
  constructor(private dir: string) {
    fs.mkdirSync(dir, { recursive: true });
  }

  async save(threadId: string, state: LatentState, steps: StepRecord[]): Promise<void> {
    const existing = await this.load(threadId);
    const version = (existing?.version ?? 0) + 1;

    const data: CheckpointData = {
      threadId,
      state: state.snapshot(),
      steps: steps.map(s => ({
        step: s.step,
        nodeName: s.nodeName,
        timestamp: s.timestamp,
      })),
      version,
      createdAt: new Date().toISOString(),
    };

    const filePath = this.#filePath(threadId);
    fs.writeFileSync(filePath, JSON.stringify(data, null, 2));
  }

  async load(threadId: string): Promise<CheckpointData | null> {
    const filePath = this.#filePath(threadId);
    if (!fs.existsSync(filePath)) return null;
    return JSON.parse(fs.readFileSync(filePath, 'utf-8'));
  }

  async list(): Promise<string[]> {
    return fs.readdirSync(this.dir)
      .filter(f => f.endsWith('.checkpoint.json'))
      .map(f => f.replace('.checkpoint.json', ''));
  }

  async delete(threadId: string): Promise<void> {
    const filePath = this.#filePath(threadId);
    if (fs.existsSync(filePath)) fs.unlinkSync(filePath);
  }

  #filePath(threadId: string): string {
    const safe = threadId.replace(/[^a-zA-Z0-9_-]/g, '_');
    return path.join(this.dir, `${safe}.checkpoint.json`);
  }
}

/** In-memory checkpointer for testing. */
export class MemoryCheckpointer implements Checkpointer {
  private store = new Map<string, CheckpointData>();

  async save(threadId: string, state: LatentState, steps: StepRecord[]): Promise<void> {
    const existing = this.store.get(threadId);
    this.store.set(threadId, {
      threadId,
      state: state.snapshot(),
      steps: steps.map(s => ({ step: s.step, nodeName: s.nodeName, timestamp: s.timestamp })),
      version: (existing?.version ?? 0) + 1,
      createdAt: new Date().toISOString(),
    });
  }

  async load(threadId: string): Promise<CheckpointData | null> {
    return this.store.get(threadId) ?? null;
  }

  async list(): Promise<string[]> {
    return Array.from(this.store.keys());
  }

  async delete(threadId: string): Promise<void> {
    this.store.delete(threadId);
  }
}
