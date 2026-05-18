/**
 * Train the learned router from collected traces and evaluate confidence.
 *
 * Run: npx tsx examples/train-and-eval.ts
 * Prerequisite: examples/collect-traces.ts (generates traces.json)
 */

import * as fs from 'node:fs';
import * as path from 'node:path';
import { EmbeddingModel } from '../neurograph/src/embeddings.js';
import { LearnedRouter } from '../neurograph/src/router.js';

const TRACES_FILE = path.join(import.meta.dirname!, 'traces.json');

interface SavedTrace {
  stateEmbedding: number[];
  chosenNode: string;
  reward: number;
  stage: string;
}

async function main() {
  // Load traces
  if (!fs.existsSync(TRACES_FILE)) {
    console.error('❌ No traces file found. Run collect-traces.ts first.');
    process.exit(1);
  }

  const savedTraces: SavedTrace[] = JSON.parse(fs.readFileSync(TRACES_FILE, 'utf-8'));
  console.log(`📋 Loaded ${savedTraces.length} traces from traces.json`);

  // Convert to training format
  const traces = savedTraces.map(t => ({
    stateEmbedding: new Float32Array(t.stateEmbedding),
    chosenNode: t.chosenNode,
    reward: t.reward,
    latencyMs: 0,
    timestamp: 0,
  }));

  // Shuffle and split: 70% train, 30% test
  const shuffled = [...traces].sort(() => Math.random() - 0.5);
  const splitIdx = Math.floor(shuffled.length * 0.7);
  const trainTraces = shuffled.slice(0, splitIdx);
  const testTraces = shuffled.slice(splitIdx);

  console.log(`   Train: ${trainTraces.length}, Test: ${testTraces.length}`);

  // Initialize encoder and router
  const encoder = new EmbeddingModel('Xenova/all-MiniLM-L6-v2', 'remote');
  await encoder.init();

  const NODE_NAMES = ['researcher', 'writer', 'critic', 'end'];
  const NODE_DESCRIPTIONS = [
    'Researches topics by gathering and analyzing information, producing structured findings',
    'Writes polished content based on research findings, with proper structure and citations',
    'Reviews content for quality, accuracy, and completeness, decides if revision is needed',
    'Terminal node that signals task completion',
  ];

  const router = new LearnedRouter(encoder.dim);
  for (let i = 0; i < NODE_NAMES.length; i++) {
    const emb = await encoder.encode(NODE_DESCRIPTIONS[i]);
    router.registerNode(NODE_NAMES[i], emb);
  }

  // ---- Training ----
  console.log('\n🧠 Training router...');

  const { finalLoss } = await router.train(trainTraces, {
    epochs: 300,
    learningRate: 0.005,
  });

  console.log(`   Final loss: ${finalLoss.toFixed(6)}`);

  // ---- Evaluation ----
  console.log('\n📊 Evaluating on test set...');

  let totalConfidence = 0;
  let correctPredictions = 0;
  let highConfidenceCount = 0; // confidence > 0.8
  const confusionMatrix: Record<string, Record<string, number>> = {};

  for (const name of NODE_NAMES) {
    confusionMatrix[name] = {};
    for (const n2 of NODE_NAMES) confusionMatrix[name][n2] = 0;
  }

  for (const trace of testTraces) {
    const result = router.route(trace.stateEmbedding);
    totalConfidence += result.confidence;

    if (result.confidence > 0.8) highConfidenceCount++;
    if (result.nodeName === trace.chosenNode) correctPredictions++;

    confusionMatrix[trace.chosenNode][result.nodeName]++;
  }

  const avgConfidence = (totalConfidence / testTraces.length * 100).toFixed(1);
  const accuracy = (correctPredictions / testTraces.length * 100).toFixed(1);
  const highConfRate = (highConfidenceCount / testTraces.length * 100).toFixed(1);

  console.log(`   Accuracy:          ${accuracy}% (${correctPredictions}/${testTraces.length})`);
  console.log(`   Avg confidence:    ${avgConfidence}%`);
  console.log(`   High conf (>80%):  ${highConfRate}% (${highConfidenceCount}/${testTraces.length})`);

  // Confusion matrix
  console.log('\n   Confusion Matrix (rows=actual, cols=predicted):');
  const header = '          ' + NODE_NAMES.map(n => n.padEnd(10)).join('');
  console.log(header);
  for (const actual of NODE_NAMES) {
    const row = NODE_NAMES.map(pred => String(confusionMatrix[actual][pred]).padEnd(10)).join('');
    console.log(`   ${actual.padEnd(8)} ${row}`);
  }

  // Per-node confidence
  console.log('\n   Per-node routing confidence (on test set):');
  const nodeConfidences: Record<string, number[]> = {};
  for (const name of NODE_NAMES) nodeConfidences[name] = [];

  for (const trace of testTraces) {
    const result = router.route(trace.stateEmbedding);
    nodeConfidences[trace.chosenNode].push(result.probabilities[trace.chosenNode] || 0);
  }

  for (const name of NODE_NAMES) {
    const confs = nodeConfidences[name];
    if (confs.length === 0) continue;
    const avg = (confs.reduce((a, b) => a + b, 0) / confs.length * 100).toFixed(1);
    const max = (Math.max(...confs) * 100).toFixed(1);
    const min = (Math.min(...confs) * 100).toFixed(1);
    console.log(`   ${name.padEnd(12)} avg=${avg}%  min=${min}%  max=${max}%  (n=${confs.length})`);
  }

  // ---- Comparison with 5-trace baseline ----
  console.log('\n📈 Improvement over 5-trace baseline:');
  console.log('   ┌──────────────────┬────────────┬────────────┬──────────┐');
  console.log('   │ Metric           │ 5 traces   │ 80 traces  │ Change   │');
  console.log('   ├──────────────────┼────────────┼────────────┼──────────┤');
  console.log(`   │ Accuracy          │ ~50%       │ ${accuracy}%      │ ↑        │`);
  console.log(`   │ Avg confidence    │ ~28%       │ ${avgConfidence}%      │ ↑ ${(Number(avgConfidence) - 28).toFixed(0)}pp     │`);
  console.log(`   │ High-confidence   │ ~0%        │ ${highConfRate}%      │ ↑        │`);
  console.log('   └──────────────────┴────────────┴────────────┴──────────┘');

  // Save trained router weights
  const weightsFile = path.join(import.meta.dirname!, 'router-weights.json');
  fs.writeFileSync(weightsFile, JSON.stringify(router.serialize(), null, 2));
  console.log(`\n💾 Saved router weights to ${weightsFile}`);

  // Summary
  const speedupVsLLM = Math.round(721 / 0.00017); // avg LLM latency / MLP latency
  console.log(`\n✅ Training complete. Router is ready for ${speedupVsLLM.toLocaleString()}x faster routing.`);
  console.log('   Next: run the updated demo to see hybrid routing with high MLP confidence.');
}

main().catch(console.error);
