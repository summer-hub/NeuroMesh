"""
Train the neural router MLP with PyTorch on GPU, export weights for TypeScript.

Architecture: 2560 → 128 → 2560 (bottleneck)
Export format: JSON compatible with TypeScript LearnedRouter.deserialize()
"""

import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import requests
from pathlib import Path

ROOT = Path(__file__).parent.parent
TRACES_FILE = ROOT / "examples" / "traces.json"
WEIGHTS_FILE = ROOT / "examples" / "router-weights.json"

HIDDEN_DIM = 128
LEARNING_RATE = 0.001
EPOCHS = 1000
BATCH_SIZE = 16

# ---- Load traces ----
with open(TRACES_FILE, encoding="utf-8") as f:
    traces = json.load(f)

# Shuffle
np.random.seed(42)
idx = np.random.permutation(len(traces))
split = int(len(traces) * 0.7)
train_traces = [traces[i] for i in idx[:split]]
test_traces = [traces[i] for i in idx[split:]]

# Get node embeddings from server
node_descriptions = {
    "researcher": "Researches topics by gathering and analyzing information, producing structured findings",
    "writer": "Writes polished content based on research findings, with proper structure and citations",
    "critic": "Reviews content for quality, accuracy, and completeness, decides if revision is needed",
    "end": "Terminal node that signals task completion",
}

node_names = list(node_descriptions.keys())
node_embs = {}
for name, desc in node_descriptions.items():
    r = requests.post("http://127.0.0.1:9876/embed", json={"input": desc})
    node_embs[name] = torch.tensor(r.json()["embedding"], dtype=torch.float32)

# Stack node embeddings: [4, 2560]
N = torch.stack([node_embs[n] for n in node_names])  # [num_nodes, dim]

# Prepare training data
DIM = 2560
X_train = torch.tensor([t["stateEmbedding"] for t in train_traces], dtype=torch.float32)
y_train = torch.tensor([node_names.index(t["chosenNode"]) for t in train_traces], dtype=torch.long)
X_test = torch.tensor([t["stateEmbedding"] for t in test_traces], dtype=torch.float32)
y_test = torch.tensor([node_names.index(t["chosenNode"]) for t in test_traces], dtype=torch.long)

print(f"Train: {len(X_train)}, Test: {len(X_test)}, Dim: {DIM}")

# ---- MLP Model ----
class RouterMLP(nn.Module):
    """Exact same architecture as TypeScript LearnedRouter.MLP for weight compatibility."""
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x, node_embeddings):
        h = F.relu(self.fc1(x))
        y = self.fc2(h)  # [batch, output_dim]
        logits = y @ node_embeddings.T  # [batch, num_nodes]
        return logits

model = RouterMLP(DIM, HIDDEN_DIM, DIM).cuda()
N = N.cuda()
X_train, y_train = X_train.cuda(), y_train.cuda()
X_test, y_test = X_test.cuda(), y_test.cuda()

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)

# ---- Training ----
print(f"\nTraining {EPOCHS} epochs...")
best_acc = 0
best_state = None

for epoch in range(EPOCHS):
    model.train()
    perm = torch.randperm(len(X_train))
    total_loss = 0

    for i in range(0, len(X_train), BATCH_SIZE):
        batch_idx = perm[i:i + BATCH_SIZE]
        xb, yb = X_train[batch_idx], y_train[batch_idx]

        logits = model(xb, N)
        loss = F.cross_entropy(logits, yb)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    scheduler.step()

    # Evaluate every 50 epochs
    if (epoch + 1) % 50 == 0:
        model.eval()
        with torch.no_grad():
            logits = model(X_test, N)
            probs = F.softmax(logits, dim=1)
            pred = torch.argmax(probs, dim=1)
            acc = (pred == y_test).float().mean().item()
            conf = probs.max(dim=1).values.mean().item()

        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        print(f"  Epoch {epoch+1:4d}: loss={total_loss/len(X_train)*BATCH_SIZE:.4f}, "
              f"test_acc={acc*100:.1f}%, test_conf={conf*100:.1f}%")

# Load best
model.load_state_dict(best_state)

# ---- Final evaluation ----
model.eval()
with torch.no_grad():
    logits = model(X_test, N)
    probs = F.softmax(logits, dim=1)
    pred = torch.argmax(probs, dim=1)
    acc = (pred == y_test).float().mean().item()
    conf = probs.max(dim=1).values.mean().item()

    # Per-node accuracy
    print(f"\nFinal: accuracy={acc*100:.1f}%, avg_confidence={conf*100:.1f}%")
    for i, name in enumerate(node_names):
        mask = y_test == i
        if mask.sum() > 0:
            n_acc = (pred[mask] == i).float().mean().item()
            n_conf = probs[mask, i].mean().item()
            print(f"  {name}: acc={n_acc*100:.0f}%, conf={n_conf*100:.0f}% (n={mask.sum().item()})")

# ---- Export weights for TypeScript ----
w1 = model.fc1.weight.data.cpu().numpy()  # [128, 2560]
b1 = model.fc1.bias.data.cpu().numpy()     # [128]
w2 = model.fc2.weight.data.cpu().numpy()   # [2560, 128]
b2 = model.fc2.bias.data.cpu().numpy()      # [2560]

# PyTorch Linear: y = xW^T + b
# Our TypeScript MLP: h = W1 @ x + b1, then y = W2 @ h + b2
# So W1_ts = w1 (already [hidden, input]), W2_ts = w2 (already [output, hidden])
# But PyTorch stores weights as [out_features, in_features], which matches our TS layout

# However, PyTorch Linear does: y = x @ W.T + b
# Our TypeScript does: y = W @ x + b
# So we need to transpose: W_ts = W_pt.T
# Actually, PyTorch Linear with [out, in] shape does: y[out] = sum(x[in] * W[out, in])
# Our TS code with W[out][in] does: y[out] = sum(W[out][in] * x[in])
# These are the same! No transpose needed.

weights_json = {
    "mlp": {
        "inputDim": DIM,
        "hiddenDim": HIDDEN_DIM,
        "outputDim": DIM,
        "w1": [row.tolist() for row in w1],  # [hiddenDim][inputDim]
        "b1": b1.tolist(),
        "w2": [row.tolist() for row in w2],  # [outputDim][hiddenDim]
        "b2": b2.tolist(),
    },
    "nodeEmbeddings": {name: node_embs[name].cpu().tolist() for name in node_names},
    "trained": True,
}

with open(WEIGHTS_FILE, "w", encoding="utf-8") as f:
    json.dump(weights_json, f)

print(f"\n💾 Weights saved to {WEIGHTS_FILE}")
print(f"   MLP: {DIM}→{HIDDEN_DIM}→{DIM} ({sum(p.numel() for p in model.parameters())} params)")
print(f"   Compatible with TypeScript LearnedRouter.deserialize()")
