"""Bisect: test chromadb upsert alone."""
import sys
sys.path.insert(0, r'E:\UniKB-main\backend')

print('import chromadb', flush=True)
import chromadb
from chromadb.config import Settings as Cfg
import os
os.makedirs(r'E:\UniKB-main\backend\data\chroma', exist_ok=True)
client = chromadb.PersistentClient(path=r'E:\UniKB-main\backend\data\chroma',
                                   settings=Cfg(anonymized_telemetry=False))
print('client ready', flush=True)
col = client.get_or_create_collection(name='debug_kb',
                                       metadata={'hnsw:space': 'cosine'})
print('collection ready', flush=True)
print('about to upsert 1 vector', flush=True)
col.upsert(ids=['c1'], documents=['hello world'], embeddings=[[0.1]*64],
           metadatas=[{'k': 'v'}])
print('upsert done', flush=True)
print('count =', col.count(), flush=True)
print('ALL DONE', flush=True)