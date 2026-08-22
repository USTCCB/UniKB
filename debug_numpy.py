"""Test numpy vector store with real embedding."""
import sys
sys.path.insert(0, r'E:\UniKB-main\backend')
from app.core.config import get_settings
s = get_settings()
print(f'backend = {s.vector_store_backend}', flush=True)
from app.rag.retriever import get_retriever
r = get_retriever('test-numpy-kb')
print(f'vector_store = {type(r.vector_store).__name__}', flush=True)
print(f'bm25_store   = {type(r.bm25_store).__name__}', flush=True)
r.add_documents(
    ids=['c1','c2'],
    documents=['产品的核心功能是文档检索', '另一个文档关于人工智能'],
    metadatas=[{'doc_id':'d1','filename':'产品手册.md'},{'doc_id':'d2','filename':'ai.md'}],
)
print(f'add done; vec_count={r.vector_store.count()}, bm25={r.bm25_store.count()}', flush=True)
hits = r.retrieve('文档检索', top_k=2)
print(f'retrieve hits={len(hits)}', flush=True)
for h in hits:
    sid = h['id']
    sim = 1 - h['distance']
    txt = h['document'][:30]
    print(f'  - id={sid} sim={sim:.4f} text={txt!r}', flush=True)
print('DONE', flush=True)