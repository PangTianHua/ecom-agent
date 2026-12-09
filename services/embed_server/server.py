from __future__ import annotations

import asyncio
import json
import os
import resource
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

# 默认使用国内可直连的 HuggingFace 镜像并关闭 Xet（避免 hf-mirror xet-read-token 429 限流）
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, Header, HTTPException
from huggingface_hub import hf_hub_download
from pydantic import BaseModel, Field
from tokenizers import Tokenizer

PRESETS: dict[str, dict[str, Any]] = {
    "qwen3-0.6b": {
        "model_name": "Qwen3-Embedding-0.6B",
        "hf_repo": "onnx-community/Qwen3-Embedding-0.6B-ONNX",
        "onnx_file": "onnx/model_int8.onnx",
        "pooling": "last_token",
        "default_dim": 512,
        "supports_mrl": True,
        "max_length": 512,
        "append_eos": True,
        "query_instruction": (
            "Given a customer service query, retrieve relevant FAQ or product policy passages"
        ),
    },
    "gte-multilingual-base": {
        "model_name": "gte-multilingual-base",
        "hf_repo": "onnx-community/gte-multilingual-base",
        "onnx_file": "onnx/model_int8.onnx",
        "pooling": "cls",
        "default_dim": 768,
        "supports_mrl": True,
        "max_length": 1024,
        "append_eos": False,
        "query_instruction": "",
    },
    "bge-base-zh": {
        "model_name": "bge-base-zh-v1.5",
        "hf_repo": "Xenova/bge-base-zh-v1.5",
        "onnx_file": "onnx/model_int8.onnx",
        "pooling": "cls",
        "default_dim": 768,
        "supports_mrl": False,
        "max_length": 512,
        "append_eos": False,
        "query_instruction": "",
    },
    "bge-small-zh": {
        "model_name": "bge-small-zh-v1.5",
        "hf_repo": "Xenova/bge-small-zh-v1.5",
        "onnx_file": "onnx/model_int8.onnx",
        "pooling": "cls",
        "default_dim": 512,
        "supports_mrl": False,
        "max_length": 512,
        "append_eos": False,
        "query_instruction": "",
    },
}


def _rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS ru_maxrss 单位为字节；Linux 为 KiB
    if sys.platform == "darwin":
        return round(usage / (1024 * 1024), 1)
    return round(usage / 1024, 1)


def _load_config() -> dict[str, Any]:
    preset_key = os.getenv("EMBED_MODEL_PRESET", "qwen3-0.6b").strip().lower()
    base = dict(PRESETS.get(preset_key, PRESETS["qwen3-0.6b"]))
    base["preset"] = preset_key
    if os.getenv("EMBED_MODEL_NAME"):
        base["model_name"] = os.getenv("EMBED_MODEL_NAME", "").strip()
    if os.getenv("EMBED_HF_REPO"):
        base["hf_repo"] = os.getenv("EMBED_HF_REPO", "").strip()
    if os.getenv("EMBED_ONNX_FILE"):
        base["onnx_file"] = os.getenv("EMBED_ONNX_FILE", "").strip()
    if os.getenv("EMBED_POOLING"):
        base["pooling"] = os.getenv("EMBED_POOLING", "").strip().lower()
    if os.getenv("EMBED_DIM"):
        base["default_dim"] = int(os.getenv("EMBED_DIM", str(base["default_dim"])))
    if os.getenv("EMBED_MAX_LENGTH"):
        base["max_length"] = int(os.getenv("EMBED_MAX_LENGTH", str(base["max_length"])))
    if os.getenv("EMBED_QUERY_INSTRUCTION") is not None:
        base["query_instruction"] = os.getenv("EMBED_QUERY_INSTRUCTION", "").strip()
    base["threads"] = max(1, int(os.getenv("EMBED_THREADS", "2")))
    base["cache_dir"] = os.getenv("EMBED_CACHE_DIR", str(Path.home() / ".cache" / "ecom-embed-models"))
    base["api_key"] = os.getenv("EMBED_API_KEY", "").strip()
    return base


class OnnxEmbeddingEngine:
    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self._lock = threading.Lock()
        self.load_seconds: float = 0.0
        self.requests_served: int = 0
        self.total_texts_encoded: int = 0
        self.total_latency_ms: float = 0.0
        self.last_latency_ms: float = 0.0

        t0 = time.perf_counter()
        cache_dir = cfg["cache_dir"]
        repo = cfg["hf_repo"]
        onnx_file = cfg["onnx_file"]

        print(f"[embed-server] Loading preset={cfg['preset']} repo={repo} file={onnx_file} ...", flush=True)
        # 优先使用本地已缓存文件，断网或镜像限流时依然可秒级重启，绝不重复消耗流量
        tok_path, _ = self._resolve_hf_file(repo, "tokenizer.json", cache_dir)
        onnx_path, freshly_downloaded = self._resolve_hf_file(repo, onnx_file, cache_dir)

        # 仅在首次联网拉取模型时尝试可选外部权重文件（例如 model_fp16.onnx_data）与 config.json
        if freshly_downloaded:
            for extra in (f"{onnx_file}_data", "config.json"):
                try:
                    hf_hub_download(repo_id=repo, filename=extra, cache_dir=cache_dir)
                except Exception:
                    pass

        self.tokenizer = Tokenizer.from_file(tok_path)
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()

        self.eos_id = self._detect_special_id(("<|endoftext|>", "</s>", "[SEP]"))
        self.pad_id = self._detect_special_id(("<|endoftext|>", "<pad>", "[PAD]", "</s>"))
        if self.pad_id is None:
            self.pad_id = 0

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = cfg["threads"]
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.enable_mem_pattern = True
        sess_opts.enable_cpu_mem_arena = True

        self.session = ort.InferenceSession(
            onnx_path,
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_meta = list(self.session.get_inputs())
        self.input_names = [i.name for i in self.input_meta]
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.primary_output = (
            "sentence_embedding"
            if "sentence_embedding" in self.output_names
            else ("last_hidden_state" if "last_hidden_state" in self.output_names else self.output_names[0])
        )
        self.load_seconds = round(time.perf_counter() - t0, 2)
        print(
            f"[embed-server] Ready in {self.load_seconds}s | inputs={len(self.input_names)} "
            f"primary_out={self.primary_output} | eos={self.eos_id} pad={self.pad_id} | PeakRSS={_rss_mb()}MB",
            flush=True,
        )

    @staticmethod
    def _resolve_hf_file(repo: str, filename: str, cache_dir: str) -> tuple[str, bool]:
        try:
            local_path = hf_hub_download(
                repo_id=repo,
                filename=filename,
                cache_dir=cache_dir,
                local_files_only=True,
            )
            return local_path, False
        except Exception:
            downloaded = hf_hub_download(repo_id=repo, filename=filename, cache_dir=cache_dir)
            return downloaded, True

    def _detect_special_id(self, candidates: tuple[str, ...]) -> int | None:
        for tok in candidates:
            tid = self.tokenizer.token_to_id(tok)
            if tid is not None:
                return int(tid)
        return None

    def _format_text(self, text: str, *, input_type: str) -> str:
        clean = (text or "").strip()
        instr = self.cfg.get("query_instruction", "")
        if input_type == "query" and instr and not clean.startswith("Instruct:"):
            return f"Instruct: {instr}\nQuery:{clean}"
        return clean

    def _tokenize_batch(self, texts: list[str], *, input_type: str) -> tuple[np.ndarray, np.ndarray, int]:
        max_len = int(self.cfg["max_length"])
        append_eos = bool(self.cfg.get("append_eos", False))
        id_seqs: list[list[int]] = []
        total_tokens = 0

        for raw in texts:
            formatted = self._format_text(raw, input_type=input_type)
            if append_eos:
                enc = self.tokenizer.encode(formatted, add_special_tokens=False)
                ids = list(enc.ids)
                if len(ids) >= max_len:
                    ids = ids[: max_len - 1]
                if self.eos_id is not None and (not ids or ids[-1] != self.eos_id):
                    ids.append(self.eos_id)
            else:
                enc = self.tokenizer.encode(formatted, add_special_tokens=True)
                ids = list(enc.ids)
                if len(ids) > max_len:
                    # 保留尾部 [SEP]/</s> 特殊标记
                    tail = ids[-1]
                    ids = ids[: max_len - 1] + [tail]
            if not ids:
                ids = [self.eos_id if self.eos_id is not None else self.pad_id]
            total_tokens += len(ids)
            id_seqs.append(ids)

        max_batch_len = max(len(s) for s in id_seqs)
        batch_size = len(id_seqs)
        input_ids = np.full((batch_size, max_batch_len), self.pad_id, dtype=np.int64)
        attention_mask = np.zeros((batch_size, max_batch_len), dtype=np.int64)
        for i, seq in enumerate(id_seqs):
            n = len(seq)
            input_ids[i, :n] = seq
            attention_mask[i, :n] = 1
        return input_ids, attention_mask, total_tokens

    def encode(
        self,
        texts: list[str],
        *,
        input_type: str = "document",
        dimensions: int | None = None,
    ) -> tuple[list[list[float]], int, float]:
        if not texts:
            return [], 0, 0.0

        with self._lock:
            t0 = time.perf_counter()
            input_ids, attention_mask, total_tokens = self._tokenize_batch(texts, input_type=input_type)
            feeds: dict[str, Any] = {}
            if "input_ids" in self.input_names:
                feeds["input_ids"] = input_ids
            if "attention_mask" in self.input_names:
                feeds["attention_mask"] = attention_mask
            if "token_type_ids" in self.input_names:
                feeds["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)
            if "position_ids" in self.input_names:
                pos = np.maximum(np.cumsum(attention_mask, axis=1) - 1, 0).astype(np.int64)
                feeds["position_ids"] = pos

            # 适配带 KV-cache 输入的 Decoder ONNX（如 onnx-community/Qwen3-Embedding-0.6B-ONNX）
            batch_size = int(input_ids.shape[0])
            for inp in self.input_meta:
                if inp.name in feeds:
                    continue
                if inp.name.startswith("past_key_values."):
                    dtype = np.float16 if "float16" in str(inp.type) else np.float32
                    shape: list[int] = []
                    for idx_dim, d in enumerate(inp.shape):
                        if idx_dim == 0:
                            shape.append(batch_size)
                        elif isinstance(d, int) and d > 0:
                            shape.append(d)
                        else:
                            # past_sequence_length = 0（首轮编码无历史缓存）
                            shape.append(0)
                    feeds[inp.name] = np.empty(tuple(shape), dtype=dtype)

            outputs = self.session.run([self.primary_output], feeds)
            arr = outputs[0]

            if arr.ndim == 2:
                pooled = arr.astype(np.float32)
            elif arr.ndim == 3:
                pooling = self.cfg["pooling"]
                if pooling == "last_token":
                    seq_idx = np.maximum(attention_mask.sum(axis=1) - 1, 0)
                    pooled = arr[np.arange(arr.shape[0]), seq_idx].astype(np.float32)
                elif pooling == "mean":
                    mask_f = attention_mask[:, :, None].astype(np.float32)
                    pooled = (arr.astype(np.float32) * mask_f).sum(axis=1) / np.maximum(mask_f.sum(axis=1), 1e-9)
                else:
                    # cls pooling
                    pooled = arr[:, 0, :].astype(np.float32)
            else:
                raise RuntimeError(f"Unsupported ONNX output ndim={arr.ndim}, shape={arr.shape}")

            target_dim = dimensions if (dimensions is not None and dimensions > 0) else int(self.cfg["default_dim"])
            if target_dim > 0 and target_dim < pooled.shape[1] and self.cfg.get("supports_mrl", False):
                pooled = pooled[:, :target_dim]

            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            pooled = pooled / np.maximum(norms, 1e-12)

            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            self.requests_served += 1
            self.total_texts_encoded += len(texts)
            self.total_latency_ms += latency_ms
            self.last_latency_ms = latency_ms
            return pooled.tolist(), total_tokens, latency_ms


CFG = _load_config()
ENGINE: OnnxEmbeddingEngine | None = None


def _get_engine() -> OnnxEmbeddingEngine:
    global ENGINE
    if ENGINE is None:
        ENGINE = OnnxEmbeddingEngine(CFG)
    return ENGINE


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    _get_engine()
    yield


app = FastAPI(title="Ecom Local ONNX Embedding Server", version="0.1.0", lifespan=_lifespan)


class EmbeddingRequest(BaseModel):
    model: str | None = None
    input: str | list[str]
    dimensions: int | None = Field(default=None, ge=16, le=4096)
    encoding_format: str | None = "float"


@app.get("/health")
def health() -> dict[str, Any]:
    eng = _get_engine()
    avg_ms = round(eng.total_latency_ms / eng.requests_served, 1) if eng.requests_served else 0.0
    return {
        "status": "ok",
        "preset": CFG["preset"],
        "model": CFG["model_name"],
        "hf_repo": CFG["hf_repo"],
        "onnx_file": CFG["onnx_file"],
        "pooling": CFG["pooling"],
        "default_dim": CFG["default_dim"],
        "max_length": CFG["max_length"],
        "threads": CFG["threads"],
        "load_seconds": eng.load_seconds,
        "rss_mb": _rss_mb(),
        "requests_served": eng.requests_served,
        "total_texts_encoded": eng.total_texts_encoded,
        "avg_latency_ms": avg_ms,
        "last_latency_ms": eng.last_latency_ms,
    }


@app.get("/v1/models")
def list_models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {
                "id": CFG["model_name"],
                "object": "model",
                "owned_by": "local-onnx",
            }
        ],
    }


@app.post("/v1/embeddings")
async def create_embeddings(
    req: EmbeddingRequest,
    authorization: str | None = Header(default=None),
    x_input_type: str | None = Header(default=None),
) -> dict[str, Any]:
    expected_key = CFG.get("api_key", "")
    if expected_key:
        token = (authorization or "").removeprefix("Bearer ").strip()
        if token != expected_key:
            raise HTTPException(status_code=401, detail="Invalid API key")

    if isinstance(req.input, str):
        texts = [req.input]
        inferred_type = "query"
    else:
        texts = [str(t) for t in req.input]
        inferred_type = "document"

    if not texts:
        raise HTTPException(status_code=400, detail="input must not be empty")
    if len(texts) > 64:
        raise HTTPException(status_code=400, detail="max 64 inputs per request")

    input_type = (x_input_type or inferred_type).strip().lower()
    if input_type not in ("query", "document"):
        input_type = inferred_type

    eng = _get_engine()
    vectors, total_tokens, latency_ms = await asyncio.to_thread(
        eng.encode,
        texts,
        input_type=input_type,
        dimensions=req.dimensions,
    )
    return {
        "object": "list",
        "model": CFG["model_name"],
        "data": [
            {"object": "embedding", "index": idx, "embedding": vec}
            for idx, vec in enumerate(vectors)
        ],
        "usage": {
            "prompt_tokens": total_tokens,
            "total_tokens": total_tokens,
        },
        "latency_ms": latency_ms,
    }


def _run_cli_benchmark() -> None:
    eng = _get_engine()
    docs = [
        "家政保洁与上门服务预约说明\n开荒保洁、擦玻璃、地毯清洗、二次精保按次计费，199元/次，大面积或别墅需上门前确认报价，提前24小时预约。",
        "退换货与七天无理由政策\n实物商品支持签收后7天无理由退换货，默认赠送运费险；上门服务未核销前随时全额退款。",
        "退款流程与到账时效\n单笔超过100元退款需人工审核确认，审核通过后1-3个工作日原路退回微信零钱或银行卡。",
        "发票开具说明\n支持开具电子普通发票，个人或企业抬头均可，提供抬头名称、税号及邮箱，1-3个工作日发送。",
    ]
    queries = [
        "500平别墅开荒保洁多少钱怎么算",
        "买完不想要了能退货吗运费谁出",
        "帮我开张公司报销用的电子发票",
    ]

    doc_vecs, d_toks, d_ms = eng.encode(docs, input_type="document")
    print(f"[bench] 4 docs ({d_toks} toks) encoded in {d_ms} ms | dim={len(doc_vecs[0])} | RSS={_rss_mb()} MB")

    d_mat = np.array(doc_vecs, dtype=np.float32)
    for q in queries:
        q_vecs, q_toks, q_ms = eng.encode([q], input_type="query")
        sims = d_mat @ np.array(q_vecs[0], dtype=np.float32)
        best = int(np.argmax(sims))
        print(
            f"[bench] query='{q}' ({q_toks} toks) -> {q_ms} ms | top1=doc[{best}] sim={sims[best]:.4f} "
            f"| all={[round(float(x), 3) for x in sims]} | RSS={_rss_mb()} MB"
        )


if __name__ == "__main__":
    if "--benchmark" in sys.argv:
        _run_cli_benchmark()
    else:
        import uvicorn

        host = os.getenv("EMBED_HOST", "0.0.0.0")
        port = int(os.getenv("EMBED_PORT", "18766"))
        uvicorn.run(app, host=host, port=port, log_level="info")
