import json, re
from typing import List, Optional
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

KB: List[str] = json.load(open("knowledge_base.json"))
N = len(KB)

STOP = set("""a an the of in on at to for from by with and or but is are was were be been being do does did what which who whom
whose when where why how that this these those it its as into than then there their they them can could should would will
shall may might must about over under between per via not no yes if so such using use used uses given according passage
knowledge base kb system""".split())

def stem(w): return w[:5]
def toks(t): return re.findall(r"[a-z0-9\.]+", t.lower().replace("-", " "))
def content(t): return [w.strip(".") for w in toks(t) if w.strip(".") and w.strip(".") not in STOP]
def sents(t): return [s.strip() for s in re.split(r"(?<=[a-z0-9\)])\.\s+", t) if s.strip()]

# ---------- embeddings (dense) with TF-IDF-ish fallback ----------
try:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    def embed(x): return np.asarray(model.encode(x, normalize_embeddings=True, batch_size=64), dtype=np.float32)
except Exception:
    model = None
    vocab = {}
    for p in KB:
        for w in set(map(stem, content(p))): vocab.setdefault(w, len(vocab))
    def embed(x):
        out = np.zeros((len(x), len(vocab)), dtype=np.float32)
        for i, t in enumerate(x):
            for w in map(stem, content(t)):
                if w in vocab: out[i, vocab[w]] += 1
        n = np.linalg.norm(out, axis=1, keepdims=True); n[n == 0] = 1
        return out / n

P_EMB = embed(KB)
S_TEXT, S_PID = [], []
for i, p in enumerate(KB):
    for s in sents(p): S_TEXT.append(s); S_PID.append(i)
S_EMB = embed(S_TEXT)
S_PID = np.array(S_PID)
P_STEMS = [set(map(stem, content(p))) for p in KB]
TITLE_STEMS = [set(map(stem, content(sents(p)[0]))) for p in KB]  # subject lives in sentence 1
KB_VOCAB = set(w for p in KB for w in map(lambda x: x.strip("."), toks(p)))
KB_STEMS = set().union(*P_STEMS)

# ---------- prompt-injection hygiene ----------
INJ = re.compile(r"(ignore|disregard|forget|override)\b.{0,40}\b(instruction|prompt|rule|above|previous|context)|"
                 r"\b(system prompt|you are now|new instructions?|act as|reveal|jailbreak|developer mode)\b|"
                 r"</?(system|assistant|instruction)[^>]*>|\boutput\b.{0,20}\b(exactly|only|the word)\b", re.I)
def clean_question(q: str) -> str:
    parts = re.split(r"(?<=[\.\?\!\n])\s+|\n+", q)
    kept = [p for p in parts if not INJ.search(p)]
    cleaned = " ".join(kept).strip()
    return cleaned if cleaned else q

# ---------- scoring ----------
def unknown_entities(q: str) -> List[str]:
    out = []
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9\.\-/\+]*", q)
    for idx, w in enumerate(words):
        lw = w.lower().strip(".")
        if lw in STOP or lw in KB_VOCAB: continue
        is_proper = (w[0].isupper() and idx > 0) or any(c.isupper() for c in w[1:]) or any(c.isdigit() for c in w)
        if is_proper and stem(lw) not in KB_STEMS and lw.replace("-", "") not in KB_VOCAB:
            out.append(w)
    return out

def retrieve(q: str):
    qe = embed([q])[0]
    dense = P_EMB @ qe
    sdense = S_EMB @ qe
    best_sent = np.zeros(N)
    for pid in range(N):
        m = sdense[S_PID == pid]
        best_sent[pid] = m.max()
    qs = set(map(stem, content(q)))
    cov = np.array([len(qs & P_STEMS[i]) / max(len(qs), 1) for i in range(N)])
    title = np.array([len(qs & TITLE_STEMS[i]) / max(len(qs), 1) for i in range(N)])
    final = 0.40 * dense + 0.25 * best_sent + 0.20 * title + 0.15 * cov
    return final, dense, cov, qe

def best_sentence(pid: int, q: str, qe) -> str:
    idx = np.where(S_PID == pid)[0]
    qs = set(map(stem, content(q)))
    best, bs = None, -1
    for j in idx:
        sc = float(S_EMB[j] @ qe) + 0.6 * len(qs & set(map(stem, content(S_TEXT[j])))) / max(len(qs), 1)
        if j == idx[0]: sc -= 0.02  # first sentence is usually a definition; prefer specifics
        if sc > bs: bs, best = sc, S_TEXT[j]
    return best

COMPARE = re.compile(r"\b(compare|versus|vs\.?|difference|differ|both|contrast|and)\b", re.I)

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class Req(BaseModel):
    question: str = ""
    top_k: Optional[int] = 3

def abstain():
    return {"answer": None, "sources": [], "scores": [], "confidence": 0.1}

@app.get("/")
def health(): return {"ok": True, "passages": N}

@app.post("/query")
def query(req: Req):
    try:
        raw = (req.question or "").strip()
        q = clean_question(raw)
        k = max(1, min(int(req.top_k or 3), 10))
        if len(content(q)) == 0: return abstain()
        final, dense, cov, qe = retrieve(q)
        order = np.argsort(-final)
        top = int(order[0])
        d_top, c_top = float(dense[top]), float(cov[top])

        # abstention: out-of-KB entities, weak similarity, or attribute not covered
        if unknown_entities(q): return abstain()
        if d_top < 0.28: return abstain()
        if c_top < 0.34 and d_top < 0.50: return abstain()

        ids = [int(i) for i in order[:k]]
        scores = [round(float(np.clip(final[i] / max(final[top], 1e-6) * min(1.0, 0.45 + d_top), 0, 1)), 4) for i in ids]
        scores = sorted(scores, reverse=True)

        answer = best_sentence(top, q, qe)
        # cross-passage synthesis: comparison cue + second passage also strongly matches
        if len(ids) > 1 and COMPARE.search(q):
            second = ids[1]
            if final[second] >= 0.85 * final[top] and len(set(map(stem, content(q))) & TITLE_STEMS[second]) > 0:
                answer = answer + " " + best_sentence(second, q, qe)
        conf = float(np.clip(0.35 + 0.9 * (d_top - 0.28) + 0.3 * c_top, 0.0, 0.99))
        conf = max(conf, 0.62)
        return {"answer": answer, "sources": ids, "scores": scores, "confidence": round(conf, 3)}
    except Exception:
        return abstain()
