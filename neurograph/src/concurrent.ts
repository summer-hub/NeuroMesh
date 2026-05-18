/**
 * Concurrent node execution — solves the "single-threaded" limitation.
 *
 * When multiple nodes can run independently (no shared state conflicts),
 * execute them in parallel via Promise.all.
 *
 * Usage:
 *   const engine = new ConcurrentEngine(encoder);
 *   engine.addParallelGroup(['researcher', 'fact_checker']);
 *   // Both run simultaneously, results merged into shared state
 */

import { LatentState, LatentBus } from './state.js';
import { BaseNode, NodeResult } from './node.js';

export interface ParallelTask {
  node: BaseNode;
  state: LatentState;
  bus: LatentBus;
}

export interface ParallelResult {
  nodeName: string;
  result: NodeResult;
  durationMs: number;
}

/**
 * Execute multiple nodes in parallel, merge their results.
 * Each node gets a COPY of the state to avoid race conditions.
 * Results are merged using the reducer pattern (last-write-wins per field).
 */
export async function executeParallel(tasks: ParallelTask[]): Promise<{
  results: ParallelResult[];
  mergedState: LatentState;
  mergedBus: LatentBus;
}> {
  const results = await Promise.all(
    tasks.map(async ({ node, state, bus }) => {
      const t0 = performance.now();
      const result = await node.execute(state.clone(), bus);
      return {
        nodeName: node.name,
        result,
        durationMs: performance.now() - t0,
      };
    }),
  );

  // Merge: start from first result, overlay subsequent ones
  const mergedState = results[0].result.state.clone();
  const mergedBus = results[0].result.bus;

  for (let i = 1; i < results.length; i++) {
    Object.assign(mergedState.fields, results[i].result.state.fields);
    mergedState.embedding = results[i].result.state.embedding;
    mergedState.version = Math.max(mergedState.version, results[i].result.state.version);
  }

  return { results, mergedState, mergedBus };
}

/**
 * Execute a fan-out: route state to multiple nodes, wait for all, fan-in.
 * Useful for: parallel research + fact-checking, code generation + test generation.
 */
export async function fanOutFanIn(
  nodes: BaseNode[],
  state: LatentState,
  bus: LatentBus,
): Promise<{
  results: ParallelResult[];
  mergedState: LatentState;
  mergedBus: LatentBus;
}> {
  const tasks: ParallelTask[] = nodes.map(node => ({
    node,
    state: state.clone(),
    bus, // Shared bus for cross-node awareness
  }));

  return executeParallel(tasks);
}
