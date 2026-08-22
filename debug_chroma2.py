"""Diagnose chromadb crash."""
import sys, traceback
print('python:', sys.version, flush=True)
import platform
print('platform:', platform.platform(), flush=True)
try:
    import sqlite3
    print('sqlite3 version:', sqlite3.sqlite_version, flush=True)
except Exception as e:
    print('sqlite3 import FAIL:', e, flush=True)

try:
    import chromadb
    print('chromadb version:', chromadb.__version__, flush=True)
except Exception as e:
    print('chromadb import FAIL:', repr(e), flush=True)
    traceback.print_exc()
    sys.exit(0)

# Try the simplest possible chromadb usage with verbose error capture
import os, tempfile
tmp = tempfile.mkdtemp(prefix='chromadb_test_')
print(f'tmp dir: {tmp}', flush=True)

try:
    from chromadb.config import Settings as Cfg
    print('Cfg imported', flush=True)
    client = chromadb.PersistentClient(path=tmp, settings=Cfg(anonymized_telemetry=False))
    print('client created', flush=True)
    col = client.get_or_create_collection(name='debug_long_name')
    print('collection ready', flush=True)
    col.upsert(ids=['a'], documents=['hi'], embeddings=[[0.1]*8])
    print('upsert ok, count=', col.count(), flush=True)
except Exception as e:
    print('CRASH:', type(e).__name__, str(e)[:500], flush=True)
    traceback.print_exc()