"""一键 smoke chat 脚本 (临时)."""
import json
import time
import requests

BASE = "http://127.0.0.1:8000"
SAMPLE = r"E:\UniKB-main\data\samples\产品手册.md"

# 1) 注册 (一次性新用户)
uname = f"u{int(time.time())}"
r = requests.post(f"{BASE}/api/v1/auth/register",
    json={"username": uname,
          "email":   f"{uname}@a.com",
          "password": "secret123"},
    timeout=30)
print("register ->", r.status_code, uname)
TOKEN = r.json()["access_token"]
H = {"Authorization": f"Bearer {TOKEN}"}

# 公共 kb (default) 只读不可写; 用用户名相关的私有 kb 自动归属当前用户
KB_ID = f"kb-{uname}"

# 2) 上传样例 (numpy 后端 + fake embedding, 几秒搞定)
t0 = time.time()
with open(SAMPLE, "rb") as f:
    up = requests.post(f"{BASE}/api/v1/documents/upload",
        headers=H,
        files={"file": ("产品手册.md", f, "text/markdown")},
        data={"kb_id": KB_ID},
        timeout=300)
print(f"upload  -> {up.status_code}  doc_id={up.json().get('doc_id')}  ({time.time()-t0:.1f}s)")

# 3) 等入库
time.sleep(2)

# 4) 一次性问答 (RAG)
t0 = time.time()
ans = requests.post(f"{BASE}/api/v1/chat",
    headers=H,
    json={"question": "产品的核心功能是什么？",
          "kb_id": KB_ID, "top_k": 3},
    timeout=120)
print(f"\nchat    -> {ans.status_code}  ({time.time()-t0:.1f}s)")
data = ans.json()
print("\n=== answer ===")
print(data.get("answer", ""))
print("\n=== sources ===")
for s in data.get("sources", []):
    sc = s.get('score', 0)
    txt = s.get('content','')[:120]
    print(f"- [{sc:.3f}] {txt}")

# 5) 流式问答
print("\n=== stream ===")
t0 = time.time()
with requests.post(f"{BASE}/api/v1/chat/stream",
    headers=H,
    json={"question": "用两句话总结这个产品",
          "kb_id": KB_ID},
    stream=True, timeout=120) as r:
    for line in r.iter_lines():
        if line:
            print(line.decode("utf-8", errors="replace"))
print(f"\nstream done ({time.time()-t0:.1f}s)")
