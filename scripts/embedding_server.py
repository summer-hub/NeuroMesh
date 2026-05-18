"""
Qwen3-Embedding-4B server — GPU-accelerated local embeddings.
Replaces MiniLM (384-dim) with Qwen3-4B (2560-dim) for much stronger semantic quality.

Usage: python scripts/embedding_server.py [port]
Port: 9876 (default)
"""

import sys
import json
import torch
import numpy as np
from http.server import HTTPServer, BaseHTTPRequestHandler
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "Qwen/Qwen3-Embedding-4B"
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 9876
BATCH_SIZE = 32

print(f"Loading {MODEL_NAME} to GPU...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
model = AutoModel.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True,
    dtype=torch.float16,
    device_map="cuda:0",
)
model.eval()
DIM = model.config.hidden_size
VRAM = torch.cuda.memory_allocated() // 1024**3

print(f"Model loaded. Dim={DIM}, VRAM={VRAM}GB")
print(f"Server: http://localhost:{PORT}")


def encode_texts(texts: list[str], is_query: bool = False) -> np.ndarray:
    """
    Encode texts with Qwen3-Embedding-4B.
    Uses mean pooling over last hidden state.
    """
    # Process in batches to avoid OOM
    all_embeddings = []

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]

        # Qwen3-Embedding uses instruction prefix for queries
        if is_query:
            batch = [f"Instruct: Represent this query for retrieval.\nQuery: {t}" for t in batch]

        inputs = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to("cuda")

        with torch.no_grad():
            outputs = model(**inputs)
            # Mean pooling over sequence length (excluding padding)
            attention_mask = inputs["attention_mask"]
            hidden = outputs.last_hidden_state
            # Masked mean pooling
            mask_expanded = attention_mask.unsqueeze(-1).expand(hidden.size()).float()
            sum_hidden = (hidden * mask_expanded).sum(dim=1)
            sum_mask = mask_expanded.sum(dim=1).clamp(min=1e-9)
            pooled = sum_hidden / sum_mask
            # L2 normalize
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            all_embeddings.append(pooled.cpu().numpy())

    return np.concatenate(all_embeddings, axis=0)


class EmbeddingHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            self._json(200, {
                "status": "ok",
                "model": MODEL_NAME,
                "dim": DIM,
                "vram_gb": VRAM,
            })
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length))

            if self.path in ("/v1/embeddings", "/embed"):
                text_input = body.get("input") or body.get("text")
                if text_input is None:
                    self._json(400, {"error": "missing 'input' or 'text' field"})
                    return

                texts = [text_input] if isinstance(text_input, str) else text_input
                is_query = body.get("is_query", False)

                embeddings = encode_texts(texts, is_query=is_query)

                if isinstance(text_input, str):
                    self._json(200, {
                        "object": "embedding",
                        "embedding": embeddings[0].tolist(),
                        "dim": DIM,
                    })
                else:
                    self._json(200, {
                        "object": "list",
                        "data": [
                            {"object": "embedding", "index": i, "embedding": e.tolist()}
                            for i, e in enumerate(embeddings)
                        ],
                        "dim": DIM,
                    })
            else:
                self._json(404, {"error": f"unknown endpoint: {self.path}"})

        except json.JSONDecodeError:
            self._json(400, {"error": "invalid JSON"})
        except Exception as e:
            self._json(500, {"error": str(e)})

    def _json(self, status, data):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps(data, ensure_ascii=False).encode())

    def log_message(self, format, *args):
        pass  # Suppress logging noise


if __name__ == "__main__":
    server = HTTPServer(("127.0.0.1", PORT), EmbeddingHandler)
    print(f"Listening on 127.0.0.1:{PORT}...")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.shutdown()
