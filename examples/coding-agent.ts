/**
 * NeuroGraph Coding Agent — complete example of integrating NeuroGraph
 * into a real agent development workflow.
 *
 * Pipeline: analyzer → planner → coder → reviewer → tester → end
 * Tools: file_write, shell_exec
 *
 * Run: npx tsx examples/coding-agent.ts
 * Requires: LLM_API_KEY env var or set below, Qwen3 embedding server
 */

import * as fs from 'node:fs';
import * as path from 'node:path';
import { EmbeddingModel } from '../neurograph/src/embeddings.js';
import { NeuroGraphEngine } from '../neurograph/src/engine.js';
import { LLMNode, ToolNode, DecisionNode, BaseNode } from '../neurograph/src/node.js';
import { LatentState, LatentBus } from '../neurograph/src/state.js';
import { LLMClient } from '../neurograph/src/llm.js';
import { LLMRouteFn, LearnedRouter } from '../neurograph/src/router.js';
import { FileCheckpointer } from '../neurograph/src/checkpoint.js';
import { executeParallel, fanOutFanIn } from '../neurograph/src/concurrent.js';
import { ExecutionMemory } from '../neurograph/src/memory.js';

// ---- Config ----
const API_KEY = process.env.LLM_API_KEY || 'sk-xxx';
const LLM_BASE_URL = process.env.LLM_BASE_URL || 'https://api.openai.com/v1';
const LLM_MODEL = process.env.LLM_MODEL || 'gpt-4o-mini';
const WEIGHTS_FILE = path.join(import.meta.dirname!, 'router-weights.json');
const OUTPUT_DIR = path.join(import.meta.dirname!, '..', 'generated');

// =====================================================================
// 1. TOOL NODES — real system interaction
// =====================================================================

const fileWriter = new ToolNode(
  'file_writer',
  'Writes generated code to disk, creating directories as needed',
  async (state: LatentState, _bus: LatentBus) => {
    let filename = String(state.fields.coder_filename || 'output.txt');
    let content = String(state.fields.coder_output || state.fields.writer_output || '');
    // Extract code from JSON coder output: parse {"code": "..."} and write the code
    try {
      const cleaned = content.replace(/```json\n?/g, '').replace(/```/g, '').trim();
      const parsed = JSON.parse(cleaned);
      if (parsed.code) {
        filename = parsed.filename || filename;
        content = parsed.code;
      }
    } catch { /* Not JSON, write as-is */ }
    const filePath = path.join(OUTPUT_DIR, filename);
    fs.mkdirSync(path.dirname(filePath), { recursive: true });
    fs.writeFileSync(filePath, content);
    return { written: filePath, size: content.length, filename };
  },
);

const shellExecutor = new ToolNode(
  'shell_executor',
  'Executes shell commands and returns stdout/stderr',
  async (state: LatentState, _bus: LatentBus) => {
    const cmd = String(state.fields.shell_command || 'echo "no command"');
    try {
      const { execSync } = await import('node:child_process');
      const stdout = execSync(cmd, { encoding: 'utf-8', timeout: 30_000, cwd: OUTPUT_DIR });
      return { stdout, stderr: '', exitCode: 0 };
    } catch (e: any) {
      return { stdout: '', stderr: e.message, exitCode: e.status || 1 };
    }
  },
);

// =====================================================================
// 2. AGENT NODES — the coding pipeline
// =====================================================================

const analyzer = new LLMNode({
  name: 'analyzer',
  description: 'Analyzes coding tasks, extracts requirements, technology constraints, and acceptance criteria',
  systemPrompt: `You are a senior software architect. Analyze the coding task and output a JSON object with:
- "summary": one-sentence summary
- "requirements": array of functional requirements
- "tech_stack": suggested languages/frameworks
- "complexity": "simple" | "medium" | "complex"
- "key_challenges": array of potential pitfalls
Be concise — max 150 words.`,
});

const planner = new LLMNode({
  name: 'planner',
  description: 'Creates step-by-step implementation plans from analyzed requirements',
  systemPrompt: `You are a technical lead. Given the analysis, create an implementation plan.
Output a JSON object with:
- "steps": array of { "step": number, "action": string, "output": string }
- "files_to_create": array of filenames
- "estimated_lines": number
Be concise — max 150 words.`,
});

const coder = new LLMNode({
  name: 'coder',
  description: 'Writes clean, production-quality code based on the implementation plan',
  systemPrompt: `You are a senior software engineer. Write complete, working code.
Output a JSON object with:
- "filename": the file to write
- "language": the programming language
- "code": the full source code
- "explanation": brief note about key decisions
Write clean, idiomatic, well-structured code. Include error handling.`,
});

const reviewer = new LLMNode({
  name: 'reviewer',
  description: 'Reviews code for bugs, style issues, security vulnerabilities, and completeness',
  systemPrompt: `You are a pragmatic code reviewer. Review the code and output a JSON object with:
- "verdict": "approved" | "needs_revision"
- "issues": array of { "severity": "critical"|"warning"|"style", "description": string, "suggestion": string }
- "score": 1-10 overall quality score

CRITICAL RULES:
- Only mark "needs_revision" if there are CRITICAL bugs (security holes, crashes, completely wrong logic).
- Style issues, missing comments, or minor improvements should NOT block approval.
- If the code is functional and reasonably well-structured, approve it even if not perfect.
- A score of 6+ should generally be approved unless there are critical issues.
Be pragmatic — working code is better than perfect code that never ships.`,
});

const tester = new LLMNode({
  name: 'tester',
  description: 'Validates code correctness through test case analysis and execution suggestions',
  systemPrompt: `You are a QA engineer. Given the code and review, output a JSON object with:
- "test_cases": array of { "name": string, "input": string, "expected": string }
- "passes_review": true/false
- "suggestions": array of testing improvements
Be concise — max 100 words.`,
});

const endNode = new DecisionNode('end', 'Terminal node', async () => 'terminated');

// =====================================================================
// 3. BUILD THE AGENT
// =====================================================================

async function buildCodingAgent(llm: LLMClient, encoder: EmbeddingModel) {
  // Wire LLM to all agent nodes
  [analyzer, planner, coder, reviewer, tester].forEach(n => n.setLLM(llm));

  // Create engine
  const engine = new NeuroGraphEngine(encoder, {
    maxSteps: 15,
    confidenceThreshold: 0.55,
    enableMonitor: false,
    collectTraces: true,
  });

  // Register agent nodes
  for (const node of [analyzer, planner, coder, reviewer, tester, endNode]) {
    await engine.registerNode(node);
  }

  // Register tool nodes
  await engine.registerNode(fileWriter);
  await engine.registerNode(shellExecutor);

  // Load pre-trained router if available
  if (fs.existsSync(WEIGHTS_FILE)) {
    try {
      const weights = JSON.parse(fs.readFileSync(WEIGHTS_FILE, 'utf-8'));
      const loaded = LearnedRouter.deserialize(weights);
      (engine.learnedRouter as any).mlp = (loaded as any).mlp;
      (engine.learnedRouter as any)._trained = true;
      console.log('   ✅ Loaded pre-trained router weights');
    } catch {
      console.log('   ⚠️  Router weights incompatible, using LLM-only routing');
    }
  }

  // LLM router — handles the full agent topology
  const llmRouter: LLMRouteFn = async (state, nodes) => {
    const lastNode = String(state.fields.last_node || '');
    const reviewerVerdict = String(state.fields.reviewer_output || '').toLowerCase();
    const revisionCount = Number(state.fields.revision_count || 0);

    // After 2 revisions, force move on regardless of verdict
    const forceApprove = revisionCount >= 2;

    // Standard pipeline flow
    const flow: Record<string, string> = {
      '': 'analyzer',
      'analyzer': 'planner',
      'planner': 'coder',
      'coder': 'reviewer',
      'reviewer': (reviewerVerdict.includes('approved') || forceApprove) ? 'tester' : 'coder',
      'tester': 'end',
    };

    if (flow[lastNode]) {
      // Track revision count
      if (lastNode === 'reviewer' && flow[lastNode] === 'coder') {
        state.fields.revision_count = revisionCount + 1;
      }
      return flow[lastNode];
    }

    // LLM fallback for unexpected states
    const nodeNames = Array.from(nodes.keys());
    const res = await llm.chat([
      { role: 'system', content: `Route the agent. Pipeline: analyzer→planner→coder→reviewer→(${reviewerVerdict.includes('approved') ? 'tester' : 'coder'})→tester→end. Nodes: ${nodeNames.join(', ')}. Output single node name.` },
      { role: 'user', content: `Last: ${lastNode}\nReviewer: ${reviewerVerdict}\nNext:` },
    ], { temperature: 0, maxTokens: 10 });
    const chosen = res.content.trim().toLowerCase();
    for (const n of nodeNames) if (chosen.includes(n.toLowerCase())) return n;
    return 'end';
  };
  engine.setLLMRouter(llmRouter);

  return engine;
}

// =====================================================================
// 4. RUN THE CODING AGENT
// =====================================================================

async function main() {
  console.log('═'.repeat(64));
  console.log('  NeuroGraph Coding Agent');
  console.log('  analyzer → planner → coder → reviewer → tester');
  console.log('═'.repeat(64));

  // Init
  const encoder = new EmbeddingModel('Qwen/Qwen3-Embedding-4B', 'remote');
  await encoder.init();
  console.log(`   Embeddings: ${encoder.dim}-dim`);

  const llm = new LLMClient({ apiKey: API_KEY, baseURL: LLM_BASE_URL, model: LLM_MODEL });
  console.log(`   LLM: ${LLM_MODEL}`);

  // Check embedding server
  try {
    await fetch('http://127.0.0.1:9876/health');
    console.log('   ✅ Embedding server OK\n');
  } catch {
    console.log('   ❌ Start: python scripts/embedding_server.py\n');
    process.exit(1);
  }

  // Build agent
  console.log('🔧 Building coding agent...');
  const engine = await buildCodingAgent(llm, encoder);

  // Checkpointer for persistence
  const checkpointer = new FileCheckpointer(path.join(import.meta.dirname!, '..', 'checkpoints'));

  console.log('   Nodes:', Array.from(engine.getNodes().keys()).join(', '));
  console.log('   Router:', engine.learnedRouter.trained ? 'MLP trained' : 'LLM-only (train with collect-traces.ts)');
  console.log('   Checkpointer: file-based');
  console.log('   Concurrency: fanOutFanIn available\n');

  // ---- Demo task ----
  const task = 'Write a TypeScript utility that parses CSV files, supports custom delimiters, handles quoted fields, and returns typed rows. Include error handling for malformed input.';

  console.log('─'.repeat(64));
  console.log('📋 Task:');
  console.log(`   ${task}`);
  console.log('─'.repeat(64));

  // ---- Execution ----
  console.log('\n🚀 Executing...\n');
  const result = await engine.run(task);

  // Display trace
  for (const step of result.steps) {
    const src = step.routingDecision.source.toUpperCase();
    const conf = (step.routingDecision.confidence * 100).toFixed(0);
    const lat = step.routingDecision.latencyMs.toFixed(0);

    console.log(`  [Step ${step.step}] → ${step.nodeName.padEnd(15)} (${src}, ${conf}% conf, ${lat}ms)`);

    // Show preview of node output
    const outputKey = `${step.nodeName}_output`;
    const output = result.finalState.fields[outputKey];
    if (output && typeof output === 'string' && output.length > 10) {
      const preview = output.slice(0, 120).replace(/\n/g, ' ');
      console.log(`           ${preview}...`);
    }
  }

  console.log(`\n  Total: ${result.totalLatencyMs.toFixed(0)}ms | Steps: ${result.steps.length}`);
  console.log(`  MLP routes: ${result.steps.filter(s => s.routingDecision.source !== 'llm').length}`);
  console.log(`  LLM routes: ${result.steps.filter(s => s.routingDecision.source === 'llm').length}`);

  // ---- Save generated code ----
  const coderOutput = String(result.finalState.fields.coder_output || '');
  if (coderOutput) {
    try {
      const parsed = JSON.parse(coderOutput.replace(/```json\n?/g, '').replace(/```/g, ''));
      if (parsed.code) {
        // Write to file
        result.finalState.fields.coder_filename = parsed.filename || 'output.ts';
        result.finalState.fields.coder_output = parsed.code;
        await fileWriter.execute(result.finalState, new LatentBus());
        console.log(`\n  📁 Wrote: generated/${parsed.filename || 'output.ts'}`);
      }
    } catch {
      // Output isn't JSON — write as-is
      result.finalState.fields.coder_filename = 'output.txt';
      result.finalState.fields.coder_output = coderOutput;
      await fileWriter.execute(result.finalState, new LatentBus());
      console.log('\n  📁 Wrote: generated/output.txt');
    }
  }

  // ---- Save checkpoint ----
  await checkpointer.save('coding-agent-demo', result.finalState, result.steps);
  console.log('  💾 Checkpoint saved: coding-agent-demo');

  // ---- Stats ----
  console.log('\n' + '─'.repeat(64));
  console.log('📊 Agent Execution Stats');
  console.log('─'.repeat(64));

  const stats = engine.getStats();
  console.log(`  Memory traces: ${stats.memory.totalTraces}`);
  console.log(`  Avg reward:    ${stats.memory.avgReward.toFixed(3)}`);
  console.log('  Node stats:');
  for (const [name, s] of Object.entries(stats.memory.nodeStats)) {
    console.log(`    ${name.padEnd(15)} ${s.count}x  avg_reward=${s.avgReward.toFixed(2)}  avg_lat=${s.avgLatencyMs}ms`);
  }

  // ---- Integration example: how to use in your own app ----
  console.log('\n' + '═'.repeat(64));
  console.log('💡 Integration Guide');
  console.log('═'.repeat(64));
  console.log(`
  // 1. Install NeuroGraph (local package)
  import { NeuroGraphEngine, LLMNode, ToolNode, FileCheckpointer }
    from './neurograph/src/index.js';

  // 2. Create your custom agent
  const myAgent = new NeuroGraphEngine(encoder, { maxSteps: 20 });
  await myAgent.registerNode(new LLMNode({
    name: 'my_processor',
    description: 'What this node does (used for embedding-based routing)',
    systemPrompt: 'Your LLM system prompt here...',
  }));

  // 3. Add tools that interact with YOUR system
  await myAgent.registerNode(new ToolNode(
    'db_query',
    'Queries the PostgreSQL database',
    async (state, bus) => {
      const sql = state.fields.sql_query;
      return pool.query(sql);
    },
  ));

  // 4. Configure LLM routing (or use pre-trained MLP)
  myAgent.setLLMRouter(myRoutingLogic);

  // 5. Add checkpoint persistence
  const ckp = new FileCheckpointer('./agent-checkpoints');
  await ckp.save('session-1', state, steps);

  // 6. Run
  const result = await myAgent.run('User task here');
  console.log(result.finalState.fields);
  `);
}

main().catch(console.error);
