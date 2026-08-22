"""Pure-Python vector store (numpy + cosine). 用来替代 chromadb.

为什么存在:
- chromadb 0.4~1.5 在 Windows + Anaconda Python 3.12 上 PersistentClient / upsert
  会直接 ACCESS_VIOLATION (-1073741819), 跨多版本无法绕.
- 这个 store 接口与 ChromaStore 完全一致 (add / query / delete / count / reset /
  get_ids_by_doc_id), 只是用 numpy 做余弦相似度, 持久化用 pickle.
- 适合中小规模 (< 几十万条). 生产想换回 chroma 只需改 VECTOR_STORE_BACKEND.

性能提示:
- query 是 O(N*d) 的全量扫, 单 kb 几十万以下足够.
- 不做 ANN 近似检索, 因为 chroma 在 win 跑不起来; 真要做大规模再换 faiss /
  hnswlib (那俩也有 C 扩展但生态更稳).
"""
from __future__ import annotations

import pickle
import threading
from pathlib import Path
from typing import List, Optional

from loguru import logger


def _l2_normalize(x):
    """行向量 L2 归一化 (in-place)."""
    import numpy as np
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


class NumpyVectorStore:
    """和 ChromaStore 同接口的纯 numpy 实现, 默认 cosine 距离."""

    def __init__(self, persist_dir: str | None = None, collection_name: str = "default"):
        from app.core.config import settings

        self.persist_dir = persist_dir or settings.chroma_persist_dir
        Path(self.persist_dir).mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        # collection_name 可能包含非法文件名字符 (如 ':'), 用 collection_name.replace 一下
        self._path = Path(self.persist_dir) / f"numpy_{collection_name.replace('/', '_')}.pkl"
        self._lock = threading.Lock()
        # 数据
        self._ids: List[str] = []
        self._docs: List[str] = []
        self._metas: List[dict] = []
        self._vecs = None  # ndarray, shape (N, D), 全部归一化
        self._load()

    # ---------- persistence ----------

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            with self._path.open("rb") as f:
                blob = pickle.load(f)
            self._ids = blob.get("ids", [])
            self._docs = blob.get("docs", [])
            self._metas = blob.get("metas", [])
            vecs = blob.get("vecs")
            if vecs is not None and len(self._ids) > 0:
                self._vecs = vecs
            logger.info(
                f"NumpyVectorStore[{self.collection_name}] loaded {len(self._ids)} vectors from {self._path}"
            )
        except Exception as e:  # noqa: BLE001
            logger.warning(f"NumpyVectorStore[{self.collection_name}] load failed, starting empty: {e}")
            self._ids, self._docs, self._metas = [], []

    def _save(self) -> None:
        import numpy as np
        blob = {
            "ids": self._ids,
            "docs": self._docs,
            "metas": self._metas,
            "vecs": self._vecs if self._vecs is not None else np.empty((0, 0), dtype=np.float32),
        }
        tmp = self._path.with_suffix(self._path.suffix + ".tmp")
        with tmp.open("wb") as f:
            pickle.dump(blob, f, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(self._path)

    # ---------- API (mirror ChromaStore) ----------

    def add(self, ids: List[str], documents: List[str], embeddings: List[List[float]],
            metadatas: Optional[List[dict]] = None) -> None:
        from app.rag.vector_store import sanitize_metadata

        import numpy as np
        safe_metas = [sanitize_metadata(m) for m in (metadatas or [])]
        if not ids:
            return
        new_vecs = np.asarray(embeddings, dtype=np.float32)
        new_vecs = _l2_normalize(new_vecs)  # cosine -> 内积

        with self._lock:
            # upsert 语义: 已存在 id 替换
            for i, _id in enumerate(ids):
                if _id in self._ids:
                    idx = self._ids.index(_id)
                    self._ids[idx] = _id
                    self._docs[idx] = documents[i] if i < len(documents) else ""
                    self._metas[idx] = safe_metas[i] if i < len(safe_metas) else {}
                    self._vecs[idx] = new_vecs[i]
                else:
                    self._ids.append(_id)
                    self._docs.append(documents[i] if i < len(documents) else "")
                    self._metas.append(safe_metas[i] if i < len(safe_metas) else {})
            # 重建 ndarray
            if self._vecs is None or len(self._vecs) != len(self._ids):
                self._vecs = new_vecs.copy() if len(self._ids) == len(new_vecs) else None
                if self._vecs is None:
                    self._vecs = np.vstack([self._vecs, new_vecs]) if self._vecs is not None else new_vecs
            self._save()
        logger.info(f"NumpyVectorStore[{self.collection_name}] upsert {len(ids)} (total {len(self._ids)})")

    def query(self, query_embedding: List[float], top_k: int = 20,
              where: Optional[dict] = None):
        from app.rag.vector_store import sanitize_metadata
        import numpy as np

        with self._lock:
            if not self._ids or self._vecs is None or len(self._vecs) == 0:
                return []
            q = np.asarray(query_embedding, dtype=np.float32)
            q = q / (np.linalg.norm(q) or 1.0)
            sims = self._vecs @ q  # 余弦相似度 (都已归一化)
            # where 过滤 (cosine 之外的 metadata 标量等值过滤, 与 chroma 行为近似)
            if where:
                # chromadb 的 where 是 AND, 支持 {"k": "v"}
                keep = np.ones(len(self._ids), dtype=bool)
                for k, v in where.items():
                    keep &= np.array([m.get(k) == v for m in self._metas], dtype=bool)
                sims = np.where(keep, sims, -np.inf)
            k = min(top_k, len(sims))
            # top-k by similarity desc
            idx = np.argpartition(-sims, k - 1)[:k] if k < len(sims) else np.arange(len(sims))
            idx = idx[np.argsort(-sims[idx])]
        out = []
        for i in idx:
            sim = float(sims[i])
            if sim == -np.inf:
                continue
            out.append({
                "id": self._ids[i],
                "document": self._docs[i],
                "metadata": self._metas[i],
                # chroma 用 distance (越小越近), 我们用相似度 -> 距离 = 1 - sim
                "distance": 1.0 - sim,
            })
        return out

    def delete(self, ids: List[str]) -> int:
        import numpy as np
        with self._lock:
            if not ids:
                return 0
            before = len(self._ids)
            keep_idx = [i for i, _id in enumerate(self._ids) if _id not in set(ids)]
            removed = before - len(keep_idx)
            if removed == 0:
                return 0
            self._ids = [self._ids[i] for i in keep_idx]
            self._docs = [self._docs[i] for i in keep_idx]
            self._metas = [self._metas[i] for i in keep_idx]
            self._vecs = self._vecs[keep_idx] if self._vecs is not None and len(self._vecs) else None
            self._save()
        return removed

    def get_ids_by_doc_id(self, doc_id: str) -> List[str]:
        with self._lock:
            return [self._ids[i] for i, m in enumerate(self._metas) if m.get("doc_id") == doc_id]

    def count(self) -> int:
        with self._lock:
            return len(self._ids)

    def reset(self) -> None:
        with self._lock:
            self._ids, self._docs, self._metas = [], [], []
            self._vecs = None
            try:
                self._path.unlink(missing_ok=True)
            except Exception:
                pass