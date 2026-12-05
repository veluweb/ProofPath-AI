"""ProofPath AI - single-file research prototype. Install requirements, then run this file."""
from __future__ import annotations

import io
import json
import re
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import fitz
import networkx as nx
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


HTML_PAGE = '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width,initial-scale=1">\n<title>ProofPath AI</title>\n<link rel="preconnect" href="https://fonts.googleapis.com">\n<link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap" rel="stylesheet">\n<style>\n:root{--bg:#0b1020;--panel:#121a2e;--panel2:#17223a;--line:#293653;--text:#edf3ff;--muted:#9eacc5;--blue:#73a7ff;--green:#50d6a0;--red:#ff7f91;--amber:#ffc66e}\n*{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at 80% 0%,#1a2b4d 0,transparent 35%),var(--bg);color:var(--text);font-family:\'DM Sans\',sans-serif}\nheader{padding:24px max(22px,calc((100vw - 1250px)/2));border-bottom:1px solid var(--line);display:flex;justify-content:space-between;align-items:center;gap:20px}\n.logo{font:700 24px \'Space Grotesk\';letter-spacing:-.8px}.logo span{color:var(--blue)}.tag{color:var(--muted);font-size:12px;border:1px solid var(--line);padding:7px 11px;border-radius:20px}\nmain{max-width:1250px;margin:28px auto;padding:0 20px}.hero{margin-bottom:22px}.hero h1{font:700 clamp(28px,4vw,42px) \'Space Grotesk\';margin:0 0 8px}.hero p{color:var(--muted);margin:0;line-height:1.6}\n.layout{display:grid;grid-template-columns: minmax(300px,.9fr) minmax(420px,1.3fr);gap:18px}.panel{background:linear-gradient(160deg,var(--panel),#10182a);border:1px solid var(--line);border-radius:17px;padding:20px;box-shadow:0 15px 40px #0002}\nh2{font:600 18px \'Space Grotesk\';margin:0 0 14px}.hint{font-size:12px;color:var(--muted);line-height:1.5}\nlabel{display:block;font-size:13px;font-weight:600;margin:15px 0 7px}textarea{width:100%;min-height:170px;resize:vertical;background:#0b1325;color:var(--text);border:1px solid var(--line);border-radius:10px;padding:12px;font:13px/1.55 \'DM Sans\';outline:none}textarea:focus{border-color:var(--blue)}\ninput[type=file]{width:100%;font-size:12px;color:var(--muted);padding:10px;background:#0b1325;border:1px dashed var(--line);border-radius:9px}\n.actions{display:flex;gap:9px;flex-wrap:wrap;margin-top:15px}button{border:0;border-radius:9px;padding:11px 15px;background:var(--blue);color:#071329;font-weight:700;cursor:pointer}button.secondary{background:#243450;color:var(--text);border:1px solid var(--line)}button:disabled{opacity:.55;cursor:wait}\n.status{margin-top:12px;color:var(--muted);font-size:12px;min-height:18px}.doclist{margin-top:12px;display:grid;gap:6px}.doc{padding:8px 10px;background:#0b1325;border-radius:8px;font-size:12px;color:var(--muted)}\n.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:9px;margin-bottom:15px}.stat{background:#0b1325;border:1px solid var(--line);padding:12px;border-radius:11px}.stat b{font:700 23px \'Space Grotesk\';display:block}.stat span{font-size:11px;color:var(--muted)}\n.tabs{display:flex;gap:7px;flex-wrap:wrap;margin:14px 0}.tab{padding:8px 11px;background:#0b1325;color:var(--muted);border:1px solid var(--line);border-radius:8px;font-size:12px}.tab.active{background:#21395f;color:#fff;border-color:#507dbd}\n.claim{padding:13px;background:#0b1325;border:1px solid var(--line);border-radius:11px;margin-bottom:9px}.claimtop{display:flex;justify-content:space-between;gap:10px;align-items:start}.claim p{font-size:13px;line-height:1.55;margin:9px 0}.pill{font-size:10px;padding:5px 7px;border-radius:20px;white-space:nowrap;background:#28344a;color:var(--amber)}.pill.possible_support{color:var(--green);background:#123a35}.pill.possible_contradiction,.pill.conflicting_evidence{color:var(--red);background:#402633}.pill.evidence_gap{color:var(--amber);background:#40351f}.evidence{border-left:2px solid #415b83;padding:8px 10px;margin:9px 0 0 5px;color:var(--muted);font-size:12px;line-height:1.5}.evidence strong{color:var(--text)}.bar{height:5px;background:#26344d;border-radius:9px;margin-top:7px;overflow:hidden}.bar i{display:block;height:100%;background:var(--blue)}\n.graph{background:#0b1325;border:1px solid var(--line);border-radius:12px;padding:12px;overflow:auto}.graph svg{width:100%;min-width:420px;height:330px}.node{fill:#1b2b48;stroke:#73a7ff;stroke-width:1.5}.node.evidence{fill:#18372f;stroke:#50d6a0}.edge{stroke:#627a9f;stroke-width:1.5;opacity:.8}.nodetext{fill:#edf3ff;font-size:11px;text-anchor:middle}.legend{font-size:11px;color:var(--muted);display:flex;gap:15px;margin-top:8px}\n.warning{font-size:11px;color:#d6b779;background:#342c1e;border:1px solid #5b4a2b;padding:11px;border-radius:9px;margin-top:13px;line-height:1.5}\n.empty{color:var(--muted);font-size:13px;padding:30px 10px;text-align:center}\n@media(max-width:850px){.layout{grid-template-columns:1fr}.stats{grid-template-columns:repeat(2,1fr)}header{align-items:flex-start;flex-direction:column}}\n</style>\n</head>\n<body>\n<header><div class="logo">ProofPath<span> AI</span></div><div class="tag">RESEARCH PROTOTYPE · v1.0</div></header>\n<main>\n<section class="hero"><h1>Trace every claim.<br><span style="color:var(--blue)">Understand its evidence.</span></h1><p>Analyze documents, discover related evidence, inspect possible contradictions and explore claim relationships.</p></section>\n<div class="layout">\n<section class="panel">\n<h2>01 · Analysis workspace</h2>\n<div class="hint">Paste an article, report or research abstract. Then add supporting documents for comparison.</div>\n<label for="article">Article / claims to analyze</label>\n<textarea id="article" placeholder="Paste your article or research text here..."></textarea>\n<label for="evidenceFiles">Upload evidence documents (PDF, TXT, MD)</label>\n<input id="evidenceFiles" type="file" multiple accept=".pdf,.txt,.md">\n<div class="doclist" id="doclist"><div class="doc">No evidence documents uploaded yet.</div></div>\n<label for="extra">Or paste evidence passages</label>\n<textarea id="extra" style="min-height:110px" placeholder="Paste evidence passages here..."></textarea>\n<div class="actions"><button id="analyzeBtn" onclick="analyze()">Analyze evidence</button><button class="secondary" onclick="loadDemo()">Load demo</button><button class="secondary" onclick="clearDocs()">Clear documents</button></div>\n<div class="status" id="status">Ready. Your documents remain in server memory only while this process is running.</div>\n</section>\n<section class="panel">\n<h2>02 · Verification dashboard</h2>\n<div class="stats">\n<div class="stat"><b id="sClaims">—</b><span>Candidate claims</span></div>\n<div class="stat"><b id="sPassages">—</b><span>Evidence passages</span></div>\n<div class="stat"><b id="sGaps">—</b><span>Evidence gaps</span></div>\n<div class="stat"><b id="sConflict">—</b><span>Conflicting cases</span></div>\n</div>\n<div class="tabs"><button class="tab active" onclick="showTab(\'claims\',this)">Claim analysis</button><button class="tab" onclick="showTab(\'graph\',this)">Evidence graph</button><button class="tab" onclick="showTab(\'method\',this)">Method & limits</button></div>\n<div id="claimsView"><div class="empty">Run an analysis or load the demo to see results.</div></div>\n<div id="graphView" style="display:none"><div class="graph" id="graph"><div class="empty">Graph will appear after analysis.</div></div><div class="legend">● Blue: claim &nbsp; ● Green: evidence</div></div>\n<div id="methodView" style="display:none"><div class="hint" id="method"></div></div>\n<div class="actions"><button class="secondary" onclick="downloadReport()">Download JSON report</button></div>\n<div class="warning">Important: similarity is not proof. Status labels are heuristic triage suggestions. Review original passages and source quality before drawing conclusions.</div>\n</section>\n</div>\n</main>\n<script>\nlet report=null;\nconst $=id=>document.getElementById(id);\nasync function refreshDocs(){\n const r=await fetch(\'/api/documents\'); const docs=await r.json();\n $(\'doclist\').innerHTML=docs.length?docs.map(d=>`<div class="doc">📄 ${esc(d.name)} · ${d.characters.toLocaleString()} characters</div>`).join(\'\'):\'<div class="doc">No evidence documents uploaded yet.</div>\';\n}\nfunction esc(s){return String(s).replace(/[&<>"\']/g,c=>({\'&\':\'&amp;\',\'<\':\'&lt;\',\'>\':\'&gt;\',\'"\':\'&quot;\',"\'":\'&#39;\'}[c]));}\n$(\'evidenceFiles\').addEventListener(\'change\',async e=>{\n if(!e.target.files.length)return;\n $(\'status\').textContent=\'Uploading documents...\';\n const fd=new FormData(); [...e.target.files].forEach(f=>fd.append(\'files\',f));\n try{const r=await fetch(\'/api/documents\',{method:\'POST\',body:fd});const data=await r.json();if(!r.ok)throw Error(data.detail||\'Upload failed\');await refreshDocs();$(\'status\').textContent=`Uploaded ${data.uploaded.length} document(s).`;}\n catch(err){$(\'status\').textContent=err.message;}\n e.target.value=\'\';\n});\nasync function analyze(){\n const article=$(\'article\').value.trim(); if(article.length<30){$(\'status\').textContent=\'Please enter at least 30 characters.\';return;}\n $(\'analyzeBtn\').disabled=true;$(\'status\').textContent=\'Analyzing claims and evidence...\';\n const fd=new FormData();fd.append(\'article\',article);fd.append(\'extra_evidence\',$(\'extra\').value);\n try{const r=await fetch(\'/api/analyze\',{method:\'POST\',body:fd});const data=await r.json();if(!r.ok)throw Error(data.detail||\'Analysis failed\');render(data);$(\'status\').textContent=\'Analysis complete. Review each passage and its original source.\';}\n catch(err){$(\'status\').textContent=err.message;}finally{$(\'analyzeBtn\').disabled=false;}\n}\nasync function loadDemo(){\n $(\'status\').textContent=\'Loading demonstration...\';\n const d=await (await fetch(\'/api/demo\')).json();\n $(\'article\').value=\'The new study method improves student examination performance. The method increases weekly practice time for learners. The approach reduces student stress during examinations. Researchers report that the method is effective for first-year students.\';\n $(\'extra\').value=\'\';render(d);$(\'status\').textContent=\'Demo loaded. The evidence is synthetic and provided only to demonstrate the workflow.\';\n}\nasync function clearDocs(){\n await fetch(\'/api/documents\',{method:\'DELETE\'});await refreshDocs();$(\'status\').textContent=\'Uploaded documents cleared from server memory.\';\n}\nfunction render(d){\n report=d;$(\'sClaims\').textContent=d.summary.claims_found;$(\'sPassages\').textContent=d.summary.evidence_passages;$(\'sGaps\').textContent=d.summary.evidence_gaps;$(\'sConflict\').textContent=d.summary.conflicting_claims;\n $(\'claimsView\').innerHTML=d.claims.length?d.claims.map((c,i)=>`<article class="claim"><div class="claimtop"><strong>Claim ${i+1}</strong><span class="pill ${c.status}">${c.status.replaceAll(\'_\',\' \')}</span></div><p>${esc(c.text)}</p><div class="hint">Best lexical similarity: ${(c.best_similarity*100).toFixed(1)}% · Possible support: ${c.support_count} · Possible contradiction: ${c.contradiction_count}</div>${c.evidence.length?c.evidence.map(e=>`<div class="evidence"><strong>${esc(e.document_name)}</strong> · ${(e.similarity*100).toFixed(1)}% match · ${esc(e.relation.replaceAll(\'_\',\' \'))}<br>${esc(e.text)}<br><span style="font-size:10px">Source heuristic: ${e.source_reliability.score} — ${esc(e.source_reliability.warning)}</span></div>`).join(\'\'):\'<div class="evidence">No sufficiently similar evidence passage found.</div>\'}</article>`).join(\'\'):\'<div class="empty">No candidate claims were extracted. Add longer factual sentences.</div>\';\n renderGraph(d.graph);\n $(\'method\').innerHTML=`<p><b>Matching:</b> ${esc(d.methodology.matching)}</p><p><b>Contradiction:</b> ${esc(d.methodology.contradiction)}</p><p><b>Dependency:</b> ${esc(d.methodology.dependency)}</p><p><b>Reliability:</b> ${esc(d.methodology.reliability)}</p><p><b>Warning:</b> ${esc(d.methodology.warning)}</p><p>Dependency edges represent shared vocabulary only. They do not prove causation or logical dependence.</p>`;\n}\nfunction renderGraph(g){\n const claims=g.nodes.filter(n=>n.type===\'claim\'), ev=g.nodes.filter(n=>n.type===\'evidence\').slice(0,12);\n const W=700,H=330, left=150,right=550;\n let svg=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Claim evidence graph">`;\n const pos={};\n claims.forEach((n,i)=>pos[n.id]={x:left,y:35+i*(260/Math.max(1,claims.length-1))});\n ev.forEach((n,i)=>pos[n.id]={x:right,y:20+i*(290/Math.max(1,ev.length-1))});\n g.evidence_edges.filter(e=>pos[e.source]&&pos[e.target]).forEach(e=>{let a=pos[e.source],b=pos[e.target];svg+=`<line class="edge" x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}"/>`;});\n claims.forEach((n,i)=>{let p=pos[n.id];svg+=`<circle class="node" cx="${p.x}" cy="${p.y}" r="22"/><text class="nodetext" x="${p.x}" y="${p.y+4}">C${i+1}</text>`;});\n ev.forEach((n,i)=>{let p=pos[n.id];svg+=`<rect class="node evidence" x="${p.x-48}" y="${p.y-13}" width="96" height="26" rx="7"/><text class="nodetext" x="${p.x}" y="${p.y+4}">E${i+1}</text>`;});\n svg+=`<text x="150" y="318" fill="#9eacc5" text-anchor="middle" font-size="11">CLAIMS</text><text x="550" y="318" fill="#9eacc5" text-anchor="middle" font-size="11">EVIDENCE PASSAGES</text></svg>`;\n $(\'graph\').innerHTML=svg;\n}\nfunction showTab(tab,btn){\n [\'claims\',\'graph\',\'method\'].forEach(t=>$(t+\'View\').style.display=t===tab?\'block\':\'none\');\n document.querySelectorAll(\'.tab\').forEach(b=>b.classList.remove(\'active\'));btn.classList.add(\'active\');\n}\nfunction downloadReport(){\n if(!report){$(\'status\').textContent=\'Run an analysis first.\';return;}\n const blob=new Blob([JSON.stringify(report,null,2)],{type:\'application/json\'}),url=URL.createObjectURL(blob),a=document.createElement(\'a\');\n a.href=url;a.download=\'proofpath-report.json\';a.click();URL.revokeObjectURL(url);\n}\nrefreshDocs();\n</script>\n</body></html>'

app = FastAPI(
    title="ProofPath AI",
    description="Explainable claim-to-evidence analysis research prototype",
    version="1.0.0",
)

# In-memory MVP store. Data resets when the server restarts.
DOCUMENTS: list[dict[str, Any]] = []
LAST_REPORT: dict[str, Any] | None = None

STOPWORDS = {
    "the","a","an","and","or","but","is","are","was","were","be","been","being",
    "to","of","in","on","for","with","as","by","at","from","that","this","these",
    "those","it","its","they","them","their","we","our","you","your","can","could",
    "may","might","will","would","should","has","have","had","do","does","did",
    "not","than","then","also","into","about","over","under","after","before",
    "which","who","what","when","where","while","because","if","there","here"
}

NEGATION = {"not", "no", "never", "cannot", "can't", "isn't", "aren't", "doesn't",
            "didn't", "without", "fails", "failed", "lack", "lacks"}
POSITIVE_CUES = {"improves", "increases", "reduces", "supports", "shows", "demonstrates",
                 "confirms", "effective", "beneficial", "successful", "higher", "better"}
NEGATIVE_CUES = {"worsens", "decreases", "does not", "no evidence", "ineffective",
                 "harmful", "fails", "failed", "lower", "worse", "contradicts"}

def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    return re.sub(r"\s+", " ", text).strip()

def split_sentences(text: str) -> list[str]:
    # Simple sentence splitter; abbreviations and decimal points may need review.
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])", clean_text(text))
    return [p.strip() for p in parts if len(p.strip()) >= 25]

def terms(text: str) -> set[str]:
    words = re.findall(r"[a-zA-Z][a-zA-Z0-9'-]{2,}", text.lower())
    return {w for w in words if w not in STOPWORDS}

def extract_claims(text: str) -> list[str]:
    sentences = split_sentences(text)
    # Candidate factual statements, excluding very short headings and questions.
    candidates = []
    for sentence in sentences:
        if sentence.endswith("?"):
            continue
        if len(terms(sentence)) < 4:
            continue
        candidates.append(sentence)
    # Keep unique candidates in original order.
    seen, result = set(), []
    for s in candidates:
        key = s.lower()
        if key not in seen:
            seen.add(key)
            result.append(s)
    return result[:40]

def extract_pdf(data: bytes) -> str:
    try:
        doc = fitz.open(stream=data, filetype="pdf")
        return clean_text(" ".join(page.get_text() for page in doc))
    except Exception as exc:
        raise ValueError(f"Could not read PDF: {exc}") from exc

def source_reliability(doc: dict[str, Any]) -> dict[str, Any]:
    # Explainable heuristic only. It does not establish source truthfulness.
    name = doc["name"].lower()
    score = 0.50
    reasons = ["Base score; source authenticity has not been independently verified."]
    if any(x in name for x in [".gov", "government", "official"]):
        score += 0.15
        reasons.append("Filename suggests an official/government source.")
    if any(x in name for x in ["journal", "research", "paper", "study", "doi"]):
        score += 0.12
        reasons.append("Filename suggests a research document.")
    if doc.get("kind") == "pdf":
        score += 0.03
        reasons.append("PDF document supplied.")
    if len(doc["text"]) > 1200:
        score += 0.05
        reasons.append("Document contains a substantial amount of text.")
    score = min(score, 0.85)
    return {"score": round(score, 2), "reasons": reasons,
            "warning": "Metadata heuristic only; verify publisher, authors, date and methods."}

def polarity(text: str) -> str:
    t = text.lower()
    neg = any(re.search(r"\b" + re.escape(w) + r"\b", t) for w in NEGATION)
    poscue = any(w in t for w in POSITIVE_CUES)
    negcue = any(w in t for w in NEGATIVE_CUES)
    if neg and poscue:
        return "negative"
    if negcue:
        return "negative"
    if poscue:
        return "positive"
    return "unknown"

def relation(claim: str, passage: str, similarity: float) -> tuple[str, str]:
    if similarity < 0.08:
        return "weak_match", "Low lexical overlap; this passage may be unrelated."
    cp, ep = polarity(claim), polarity(passage)
    if cp != "unknown" and ep != "unknown" and cp != ep:
        return "possible_contradiction", "Wording polarity differs; human review is required."
    if cp != "unknown" and ep == cp:
        return "possible_support", "Wording appears directionally consistent; verify context."
    return "related_unclassified", "Related wording found, but support or contradiction is unclear."

def analyze(article: str, evidence_docs: list[dict[str, Any]]) -> dict[str, Any]:
    claims = extract_claims(article)
    passages: list[dict[str, Any]] = []
    for doc in evidence_docs:
        for idx, sentence in enumerate(split_sentences(doc["text"])):
            if len(terms(sentence)) >= 3:
                passages.append({
                    "id": f'{doc["id"]}_p{idx+1}',
                    "document_id": doc["id"],
                    "document_name": doc["name"],
                    "text": sentence,
                    "source_reliability": source_reliability(doc),
                })

    if passages:
        corpus = [c for c in claims] + [p["text"] for p in passages]
        matrix = TfidfVectorizer(ngram_range=(1, 2), max_features=12000).fit_transform(corpus)
        sim = cosine_similarity(matrix[:len(claims)], matrix[len(claims):])
    else:
        sim = np.zeros((len(claims), 0))

    claim_results = []
    evidence_edges = []
    for i, claim in enumerate(claims):
        matches = []
        if passages:
            ranked = np.argsort(sim[i])[::-1][:5]
            for j in ranked:
                score = float(sim[i][j])
                if score < 0.025:
                    continue
                p = passages[int(j)]
                rel, explanation = relation(claim, p["text"], score)
                item = {
                    **p,
                    "similarity": round(score, 3),
                    "relation": rel,
                    "explanation": explanation,
                }
                matches.append(item)
                evidence_edges.append({
                    "source": f"claim_{i+1}", "target": p["id"],
                    "relation": rel, "weight": round(score, 3)
                })
        best = matches[0]["similarity"] if matches else 0.0
        supporting = sum(m["relation"] == "possible_support" for m in matches)
        contradicting = sum(m["relation"] == "possible_contradiction" for m in matches)
        status = "evidence_gap" if best < 0.08 else (
            "conflicting_evidence" if supporting and contradicting else
            "possible_support" if supporting else
            "possible_contradiction" if contradicting else "needs_review"
        )
        claim_results.append({
            "id": f"claim_{i+1}",
            "text": claim,
            "status": status,
            "best_similarity": round(best, 3),
            "support_count": supporting,
            "contradiction_count": contradicting,
            "evidence": matches,
        })

    # Shared-term dependency links: association only, never causal proof.
    dependency_edges = []
    for i in range(len(claims)):
        ti = terms(claims[i])
        for j in range(i + 1, len(claims)):
            tj = terms(claims[j])
            union = ti | tj
            overlap = len(ti & tj) / len(union) if union else 0
            if overlap >= 0.18:
                dependency_edges.append({
                    "source": f"claim_{i+1}", "target": f"claim_{j+1}",
                    "overlap": round(overlap, 3),
                    "relation": "shared_concepts",
                    "warning": "Conceptual overlap only; not a proven dependency."
                })

    nodes = [{"id": c["id"], "label": f'Claim {i+1}', "type": "claim",
              "status": c["status"], "text": c["text"]}
             for i, c in enumerate(claim_results)]
    for p in passages:
        nodes.append({"id": p["id"], "label": p["document_name"][:24],
                      "type": "evidence", "text": p["text"]})
    report = {
        "project": "ProofPath AI",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "summary": {
            "claims_found": len(claim_results),
            "evidence_passages": len(passages),
            "evidence_gaps": sum(c["status"] == "evidence_gap" for c in claim_results),
            "conflicting_claims": sum(c["status"] == "conflicting_evidence" for c in claim_results),
        },
        "claims": claim_results,
        "graph": {"nodes": nodes, "evidence_edges": evidence_edges,
                  "dependency_edges": dependency_edges},
        "methodology": {
            "matching": "TF-IDF cosine similarity",
            "contradiction": "Simple wording-polarity heuristic",
            "dependency": "Shared-keyword Jaccard overlap",
            "reliability": "Transparent filename/document-metadata heuristic",
            "warning": "All labels are triage suggestions, not verified truth judgments."
        }
    }
    return report

@app.get("/", response_class=HTMLResponse)
async def home():
    return HTML_PAGE

@app.get("/api/health")
async def health():
    return {"status": "ok", "documents_in_memory": len(DOCUMENTS)}

@app.post("/api/documents")
async def upload_documents(files: list[UploadFile] = File(...)):
    added = []
    for file in files:
        name = Path(file.filename or "uploaded.txt").name
        suffix = Path(name).suffix.lower()
        data = await file.read()
        if suffix == ".pdf":
            text = extract_pdf(data)
            kind = "pdf"
        elif suffix in {".txt", ".md"}:
            text = clean_text(data.decode("utf-8", errors="replace"))
            kind = suffix[1:]
        else:
            raise HTTPException(400, f"Unsupported file type: {suffix}. Use PDF, TXT or MD.")
        if not text:
            raise HTTPException(400, f"No readable text found in {name}.")
        digest = hashlib.sha256(data).hexdigest()[:12]
        doc_id = f"doc_{digest}"
        record = {"id": doc_id, "name": name, "kind": kind, "text": text}
        DOCUMENTS[:] = [d for d in DOCUMENTS if d["id"] != doc_id]
        DOCUMENTS.append(record)
        added.append({"id": doc_id, "name": name, "characters": len(text)})
    return {"uploaded": added, "total_documents": len(DOCUMENTS)}

@app.get("/api/documents")
async def list_documents():
    return [{"id": d["id"], "name": d["name"], "characters": len(d["text"])}
            for d in DOCUMENTS]

@app.delete("/api/documents")
async def clear_documents():
    DOCUMENTS.clear()
    return {"cleared": True}

@app.post("/api/analyze")
async def run_analysis(article: str = Form(...), extra_evidence: str = Form("")):
    global LAST_REPORT
    if len(article.strip()) < 30:
        raise HTTPException(400, "Please enter at least 30 characters of article text.")
    docs = list(DOCUMENTS)
    if extra_evidence.strip():
        docs.append({"id": "pasted_evidence", "name": "Pasted evidence",
                     "kind": "text", "text": clean_text(extra_evidence)})
    LAST_REPORT = analyze(article, docs)
    return JSONResponse(LAST_REPORT)

@app.get("/api/report")
async def get_report():
    if LAST_REPORT is None:
        raise HTTPException(404, "No analysis report is available yet.")
    return JSONResponse(LAST_REPORT)

@app.get("/api/demo")
async def demo():
    sample_article = (
        "The new study method improves student examination performance. "
        "The method increases weekly practice time for learners. "
        "The approach reduces student stress during examinations. "
        "Researchers report that the method is effective for first-year students."
    )
    sample_evidence = [
        {"id": "demo_a", "name": "Research Study A.pdf", "kind": "pdf",
         "text": "The study method improves examination performance in the observed group. "
                 "The method increased weekly practice time. Researchers observed benefits "
                 "among first-year students."},
        {"id": "demo_b", "name": "Independent Research B.pdf", "kind": "pdf",
         "text": "The intervention did not reduce stress in the tested population. "
                 "The study found no clear evidence of improved examination outcomes."}
    ]
    global LAST_REPORT
    LAST_REPORT = analyze(sample_article, sample_evidence)
    return JSONResponse(LAST_REPORT)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
