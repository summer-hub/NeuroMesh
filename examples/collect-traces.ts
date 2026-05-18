/**
 * Trace Collector — Gather 80 routing traces from LLM to train the neural router.
 *
 * Run: npx tsx examples/collect-traces.ts
 * Output: examples/traces.json (reusable, no need to re-collect)
 * Requires: LLM_API_KEY env var or set below
 */

import * as fs from 'node:fs';
import * as path from 'node:path';
import { EmbeddingModel } from '../neurograph/src/embeddings.js';
import { LatentState } from '../neurograph/src/state.js';
import { LLMClient } from '../neurograph/src/llm.js';

const API_KEY = process.env.LLM_API_KEY || 'sk-xxx';
const LLM_BASE_URL = process.env.LLM_BASE_URL || 'https://api.openai.com/v1';
const LLM_MODEL = process.env.LLM_MODEL || 'gpt-4o-mini';
const TRACES_FILE = path.join(import.meta.dirname!, 'traces.json');
const NUM_TRACES = 80;

// ---- Scenario Generator ----
// Covers: startup, post-research, post-write, post-critic, edge cases

const TOPICS = [
  'quantum computing applications in drug discovery',
  'AI safety and alignment research trends',
  'transformer architecture improvements for long context',
  'reinforcement learning for robotic manipulation',
  'graph neural networks for molecular property prediction',
  'federated learning privacy guarantees',
  'diffusion models for protein structure generation',
  'neuromorphic computing hardware advances',
];

interface Scenario {
  fields: Record<string, unknown>;
  stage: string;
}

function generateScenarios(): Scenario[] {
  const scenarios: Scenario[] = [];

  // Stage 1: Startup (no previous node)
  for (const topic of TOPICS) {
    scenarios.push({ fields: { input: topic, last_node: '' }, stage: 'startup' });
    scenarios.push({
      fields: { input: `Research the following: ${topic}`, last_node: '', goal: 'comprehensive analysis' },
      stage: 'startup',
    });
  }

  // Stage 2: After researcher (should route to writer)
  const researchOutputs = [
    'Finding: quantum superposition enables parallel state exploration with 40% speedup over classical methods',
    'Research complete: 5 key findings about AI safety including scalable oversight and reward misspecification',
    'Analysis done: transformer context windows can be extended via ring attention and sliding window approaches',
    'Key insight: reinforcement learning policies benefit from world model pretraining in manipulation tasks',
    'Findings: GNNs achieve state-of-the-art on QM9 benchmark with 3D positional encoding',
    'Research: federated learning can guarantee differential privacy with 2% accuracy tradeoff',
    'Discovery: diffusion models generate valid protein structures 10x faster than AlphaFold2',
    'Analysis: neuromorphic chips achieve 1000x energy efficiency for spiking neural networks',
  ];

  for (const output of researchOutputs) {
    scenarios.push({
      fields: { researcher_output: output, last_node: 'researcher', input: 'various' },
      stage: 'post-research',
    });
  }

  // Stage 3: After writer (should route to critic)
  const writerOutputs = [
    'Draft article: Quantum computing leverages qubit superposition for exponentially faster drug screening...',
    'Summary: AI safety research focuses on three pillars — alignment, robustness, and interpretability...',
    'Content: Long-context transformers now support 1M+ tokens via novel attention mechanisms...',
  ];

  for (const output of writerOutputs) {
    scenarios.push({
      fields: { writer_output: output, last_node: 'writer', input: 'various' },
      stage: 'post-writer',
    });
    // Also add with quality indicator
    scenarios.push({
      fields: { writer_output: output, last_node: 'writer', quality: 'good', input: 'various' },
      stage: 'post-writer-good',
    });
    scenarios.push({
      fields: { writer_output: 'Incomplete draft, needs more detail...', last_node: 'writer', quality: 'poor', input: 'various' },
      stage: 'post-writer-poor',
    });
  }

  // Stage 4: After critic (accept → end, revise → writer)
  scenarios.push({
    fields: { critic_output: 'accept', last_node: 'critic', input: 'various' },
    stage: 'post-critic-accept',
  });
  scenarios.push({
    fields: { critic_output: 'accept', last_node: 'critic', quality: 'high', input: 'various' },
    stage: 'post-critic-accept',
  });
  scenarios.push({
    fields: { critic_output: 'revise', last_node: 'critic', input: 'various' },
    stage: 'post-critic-revise',
  });
  scenarios.push({
    fields: { critic_output: 'revise', last_node: 'critic', quality: 'low', input: 'various' },
    stage: 'post-critic-revise',
  });
  scenarios.push({
    fields: { critic_output: 'needs more technical depth', last_node: 'critic', input: 'various' },
    stage: 'post-critic-revise',
  });

  // Stage 5: Edge cases
  scenarios.push({
    fields: { last_node: 'critic', critic_output: 'accept', iteration: 3, input: 'various' },
    stage: 'edge-max-iterations',
  });
  scenarios.push({
    fields: { last_node: 'writer', writer_output: '', input: 'various' },
    stage: 'edge-empty-output',
  });
  scenarios.push({
    fields: { last_node: 'researcher', researcher_output: 'ERROR: API timeout', input: 'various' },
    stage: 'edge-error',
  });

  // Fill up to NUM_TRACES with varied combinations
  while (scenarios.length < NUM_TRACES) {
    const topic = TOPICS[scenarios.length % TOPICS.length];
    const stageIdx = scenarios.length % 5;
    switch (stageIdx) {
      case 0:
        scenarios.push({ fields: { input: topic, last_node: '' }, stage: 'startup' });
        break;
      case 1:
        scenarios.push({
          fields: { researcher_output: `Research finding #${scenarios.length}: important discovery`, last_node: 'researcher', input: topic },
          stage: 'post-research',
        });
        break;
      case 2:
        scenarios.push({
          fields: { writer_output: `Draft #${scenarios.length}`, last_node: 'writer', input: topic },
          stage: 'post-writer',
        });
        break;
      case 3:
        scenarios.push({
          fields: { critic_output: scenarios.length % 2 === 0 ? 'accept' : 'revise', last_node: 'critic', input: topic },
          stage: 'post-critic',
        });
        break;
      case 4:
        scenarios.push({
          fields: { input: `Edge case: ${topic}`, last_node: '', goal: 'handle gracefully' },
          stage: 'startup-edge',
        });
        break;
    }
  }

  return scenarios.slice(0, NUM_TRACES);
}

// ---- Router definition (same as demo) ----
const NODE_LIST = [
  { name: 'researcher', desc: 'Researches topics by gathering and analyzing information, producing structured findings' },
  { name: 'writer', desc: 'Writes polished content based on research findings, with proper structure and citations' },
  { name: 'critic', desc: 'Reviews content for quality, accuracy, and completeness, decides if revision is needed' },
  { name: 'end', desc: 'Terminal node that signals task completion' },
];

async function llmRoute(scenario: Scenario, ds: any): Promise<string> {
  const lastNode = (scenario.fields.last_node as string) || '(start)';
  const stateSummary = JSON.stringify(scenario.fields).slice(0, 500);
  const nodeListStr = NODE_LIST.map(n => `- ${n.name}: ${n.desc}`).join('\n');

  const result = await ds.chat([
    {
      role: 'system',
      content:
        'You are an agent router. Given the current state and available nodes, ' +
        'output ONLY the name of the next node to execute. Expected flow: ' +
        'researcher → writer → critic → (writer if revise needed) → end. ' +
        'Rules: after researcher→writer, after writer→critic, ' +
        'after critic: if "accept"→end, if "revise"→writer, ' +
        'from start→researcher. Output single word only.',
    },
    {
      role: 'user',
      content: `Last node: ${lastNode}\nState: ${stateSummary}\n\nNodes:\n${nodeListStr}\n\nNext node:`,
    },
  ], { temperature: 0, maxTokens: 20 });

  const chosen = result.content.trim().toLowerCase();
  for (const n of NODE_LIST) {
    if (chosen.includes(n.name)) return n.name;
  }
  // Fallback logic
  if (lastNode === '(start)' || lastNode === '') return 'researcher';
  if (lastNode === 'researcher') return 'writer';
  if (lastNode === 'writer') return 'critic';
  if (lastNode === 'critic') {
    const output = String(scenario.fields.critic_output || '').toLowerCase();
    return output.includes('revise') ? 'writer' : 'end';
  }
  return 'end';
}

// ---- Main ----
async function main() {
  // Check if traces already exist
  if (fs.existsSync(TRACES_FILE)) {
    const existing = JSON.parse(fs.readFileSync(TRACES_FILE, 'utf-8'));
    if (existing.length >= NUM_TRACES) {
      console.log(`✅ ${existing.length} traces already cached at ${TRACES_FILE}`);
      console.log('   Delete the file to re-collect, or run with existing data.');
      return;
    }
    console.log(`📋 Found ${existing.length} existing traces, collecting ${NUM_TRACES - existing.length} more...`);
  }

  console.log(`🎯 Collecting ${NUM_TRACES} routing traces from LLM...\n`);

  const encoder = new EmbeddingModel('Xenova/all-MiniLM-L6-v2', 'remote');
  await encoder.init();

  const ds = new LLMClient({ apiKey: API_KEY, baseURL: LLM_BASE_URL, model: LLM_MODEL });

  // Quick connectivity check
  try {
    await ds.chat([{ role: 'user', content: 'hi' }], { maxTokens: 5 });
    console.log('✅ LLM connection OK\n');
  } catch (e: any) {
    console.error(`❌ LLM connection failed: ${e.message}`);
    process.exit(1);
  }

  const scenarios = generateScenarios();
  console.log(`Generated ${scenarios.length} scenarios`);
  console.log(`Stage distribution: startup=${scenarios.filter(s => s.stage === 'startup').length}, post-research=${scenarios.filter(s => s.stage.startsWith('post-research')).length}, post-writer=${scenarios.filter(s => s.stage.startsWith('post-writer')).length}, post-critic=${scenarios.filter(s => s.stage.startsWith('post-critic')).length}, edge=${scenarios.filter(s => s.stage.startsWith('edge')).length}\n`);

  const traces: Array<{
    stateEmbedding: number[];
    chosenNode: string;
    reward: number;
    latencyMs: number;
    stage: string;
    stateFields: Record<string, unknown>;
  }> = [];

  let correctCount = 0;
  let totalLatency = 0;

  for (let i = 0; i < scenarios.length; i++) {
    const scenario = scenarios[i];
    const state = new LatentState(
      await encoder.encode(JSON.stringify(scenario.fields)),
      scenario.fields,
    );

    const t0 = performance.now();
    const chosen = await llmRoute(scenario, ds);
    const latency = Math.round(performance.now() - t0);
    totalLatency += latency;

    // Validate correctness based on expected flow
    const lastNode = (scenario.fields.last_node as string) || '';
    let expected = '';
    if (!lastNode) expected = 'researcher';
    else if (lastNode === 'researcher') expected = 'writer';
    else if (lastNode === 'writer') expected = 'critic';
    else if (lastNode === 'critic') {
      const output = String(scenario.fields.critic_output || '').toLowerCase();
      expected = output.includes('revise') ? 'writer' : 'end';
    }

    const correct = chosen === expected;
    if (correct) correctCount++;

    traces.push({
      stateEmbedding: Array.from(state.embedding),
      chosenNode: chosen,
      reward: correct ? 0.9 : -0.3,
      latencyMs: latency,
      stage: scenario.stage,
      stateFields: scenario.fields,
    });

    const marker = correct ? '✅' : '❌';
    const progress = `[${(i + 1).toString().padStart(2)}/${scenarios.length}]`;
    console.log(`${progress} ${marker} ${scenario.stage.padEnd(20)} "${lastNode || '(start)'}" → "${chosen}" (${latency}ms)`);

    // Rate limiting — be polite
    if (i < scenarios.length - 1) await new Promise(r => setTimeout(r, 50));
  }

  // Save to file
  fs.writeFileSync(TRACES_FILE, JSON.stringify(traces, null, 2));
  console.log(`\n💾 Saved ${traces.length} traces to ${TRACES_FILE}`);

  // Stats
  const accuracy = (correctCount / scenarios.length * 100).toFixed(1);
  const avgLatency = Math.round(totalLatency / scenarios.length);
  console.log(`\n📊 Collection Stats:`);
  console.log(`   Accuracy:       ${accuracy}% (${correctCount}/${scenarios.length})`);
  console.log(`   Avg latency:    ${avgLatency}ms`);
  console.log(`   Total API cost: ~$${(scenarios.length * 0.00014).toFixed(4)}`);
}

main().catch(console.error);
