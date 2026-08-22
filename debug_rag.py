"""Direct RAG pipeline test (bypass HTTP, no HyDE LLM call)."""
import sys
sys.path.insert(0, r'E:\UniKB-main\backend')
from pathlib import Path

print('STEP 1: import', flush=True)
from app.core.config import get_settings
s = get_settings()
print(f'  hyde_enabled={s.hyde_enabled}, max_chunks={s.hyde_index_max_chunks}', flush=True)

print('STEP 2: parse + clean + chunk sample doc', flush=True)
from app.rag.parser import DocumentParser
from app.rag.cleaner import DocumentCleaner
from app.rag.chunker import TextChunker
from app.rag.metadata import MetadataEnhancer
sample = Path(r'E:\UniKB-main\data\samples\产品手册.md')
raw = DocumentParser().parse(str(sample))
print(f'  raw len={len(raw)}', flush=True)
text = DocumentCleaner(enabled=s.cleaner_enabled).clean(raw)
print(f'  cleaned len={len(text)}', flush=True)
chunks = TextChunker(
    adaptive=s.adaptive_chunking_enabled,
    adaptive_chunk_size=s.adaptive_chunk_size,
    adaptive_short_doc_chars=s.adaptive_short_doc_chars,
).split(text, doc_id='doc_test')
print(f'  chunks={len(chunks)}', flush=True)

print('STEP 3: enrich WITHOUT LLM (hyde disabled)', flush=True)
enhancer = MetadataEnhancer(hyde_enabled=False)
for c in chunks:
    c.metadata |= enhancer.enrich_with_hyde(c.text, llm=None)
print(f'  metadata enriched, sample keys={list(chunks[0].metadata.keys())}', flush=True)

print('STEP 4: get retriever', flush=True)
from app.rag.retriever import get_retriever
r = get_retriever('test-kb-debug')
print(f'  retriever ready, type={type(r).__name__}', flush=True)

print('STEP 5: add_documents (sync, main thread)', flush=True)
ids = [c.metadata['chunk_id'] for c in chunks]
docs = [c.text for c in chunks]
metas = [c.metadata | {'filename': '产品手册.md', 'user': 'debug'} for c in chunks]
r.add_documents(ids=ids, documents=docs, metadatas=metas)
print(f'  add_documents done; vector_count={r.vector_store.count()}, bm25_count={r.bm25_store.count()}', flush=True)

print('STEP 6: retrieve (sync)', flush=True)
hits = r.retrieve('产品的核心功能是什么', top_k=3)
print(f'  hits={len(hits)}', flush=True)
for h in hits:
    sid = h['id'][:24]
    sc = h.get('rrf_score') or 0.0
    txt = h['document'][:60].replace('\n', ' ')
    print(f'    - id={sid}... score={sc:.4f} text={txt!r}', flush=True)
print('ALL DONE', flush=True)