"""Generate the production architecture as draw.io XML with a hand-tuned layout."""
import sys
from xml.sax.saxutils import escape

GROUP = "rounded=1;arcSize=3;whiteSpace=wrap;html=1;verticalAlign=top;align=left;spacingLeft=10;spacingTop=4;fontStyle=1;fontSize=13;dashed=1;"
STY = {
    "client": "rounded=1;whiteSpace=wrap;html=1;fillColor=#ffffff;strokeColor=#666666;fontSize=12;",
    "edge": "rounded=1;whiteSpace=wrap;html=1;fillColor=#e1d5e7;strokeColor=#9673a6;fontSize=12;",
    "compute": "rounded=1;whiteSpace=wrap;html=1;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=12;",
    "store": "shape=cylinder3;whiteSpace=wrap;html=1;boundedLbl=1;size=8;fillColor=#dae8fc;strokeColor=#6c8ebf;fontSize=12;",
    "queue": "shape=process;whiteSpace=wrap;html=1;backgroundOutline=1;size=0.08;fillColor=#dae8fc;strokeColor=#6c8ebf;fontSize=12;",
    "ext": "rounded=1;whiteSpace=wrap;html=1;fillColor=#ffe6cc;strokeColor=#d79b00;fontSize=12;",
    "ops": "rounded=1;whiteSpace=wrap;html=1;fillColor=#f8cecc;strokeColor=#b85450;fontSize=12;",
}

groups = [  # id, label, x, y, w, h, fill, stroke
    ("g_clients", "Clients", 20, 200, 180, 230, "#fafafa", "#999999"),
    ("g_edge", "Edge &amp; security", 240, 200, 220, 470, "#f6f2fb", "#9673a6"),
    ("g_k8s", "Kubernetes cluster · multi-AZ · autoscaled", 500, 120, 520, 640, "#f3faf2", "#82b366"),
    ("g_ai", "Model providers (via LLM gateway: retries, fallback model, quotas)", 1080, 20, 560, 160, "#fff8ef", "#d79b00"),
    ("g_data", "Managed data services", 1080, 240, 560, 520, "#f2f7fd", "#6c8ebf"),
    ("g_pg", "PostgreSQL cluster (HA primary + read replicas)", 1100, 268, 520, 277, "#ffffff", "#6c8ebf"),
    ("g_ops", "Platform &amp; operations", 20, 800, 1620, 150, "#fdf5f5", "#b85450"),
]

nodes = [  # id, style, label, x, y, w, h
    ("emp", "client", "<b>Store employees</b><br>browser", 40, 250, 140, 60),
    ("adm", "client", "<b>Policy admins</b><br>upload PDFs", 40, 340, 140, 60),
    ("waf", "edge", "<b>CDN + WAF</b><br>TLS termination", 260, 250, 180, 60),
    ("gw", "edge", "<b>API gateway / ingress</b><br>JWT auth · rate limits<br>request size limits", 260, 400, 180, 80),
    ("idp", "edge", "<b>Identity provider</b><br>OIDC SSO<br>roles: employee, policy-admin", 260, 570, 180, 70),
    ("ui", "compute", "<b>Chat UI</b><br>stateless pods (HPA)", 530, 250, 160, 60),
    ("api", "compute", "<b>Policy Query API</b><br>FastAPI + LangGraph agent<br>tools: resolve version · search ·<br>get section · compare versions<br><i>stateless pods, HPA on RPS / p95</i>", 530, 370, 230, 110),
    ("rr", "compute", "<b>Reranker</b><br>cross-encoder<br>CPU/GPU node pool", 790, 250, 160, 70),
    ("ing", "compute", "<b>Ingestion API</b><br>upload · job status<br>document registry", 530, 570, 200, 80),
    ("wrk", "compute", "<b>Ingestion workers</b><br>parse · chunk · embed<br><i>KEDA: scale on queue depth</i>", 790, 570, 200, 80),
    ("llm", "ext", "<b>Chat LLM</b><br>planning · grading<br>answer · verification", 1110, 65, 230, 85),
    ("emb", "ext", "<b>Embedding model</b><br>query + document embeddings", 1380, 65, 230, 85),
    ("mem", "store", "<b>Session memory</b><br>LangGraph checkpointer", 1300, 292, 160, 70),
    ("aud", "store", "<b>Audit log</b><br>question · evidence ids<br>answer · model/prompt ver.", 1475, 292, 135, 90),
    ("pgr", "store", "<b>Read replicas</b><br>retrieval traffic", 1120, 380, 150, 90),
    ("pgp", "store", "<b>Primary</b><br>documents · versions<br>chunks + pgvector HNSW<br>full-text (GIN)", 1300, 365, 160, 120),
    ("q", "queue", "<b>Job queue</b><br>+ dead-letter queue", 1110, 580, 150, 60),
    ("obj", "store", "<b>Object storage</b><br>original PDFs<br>immutable · versioned", 1290, 570, 160, 110),
    ("redis", "store", "<b>Redis</b><br>answer &amp; embedding<br>cache · rate limits", 1475, 570, 140, 100),
    ("obs", "ops", "<b>OpenTelemetry</b> (all services)<br>metrics · logs · traces<br>dashboards &amp; alerts", 60, 850, 300, 70),
    ("lt", "ops", "<b>LLM tracing &amp; evals</b><br>Langfuse / LangSmith<br>per-step agent traces", 440, 850, 300, 70),
    ("sec", "ops", "<b>Secrets manager</b><br>API keys, DB credentials<br>injected into pods at runtime", 820, 850, 300, 70),
    ("ci", "ops", "<b>CI/CD</b><br>lint · tests · offline eval gate<br>image build · IaC deploy", 1200, 850, 300, 70),
]

def X(ex, ey): return f"exitX={ex};exitY={ey};exitDx=0;exitDy=0;"
def N(ex, ey): return f"entryX={ex};entryY={ey};entryDx=0;entryDy=0;"

edges = [  # src, dst, label, extra style, waypoints
    ("emp", "waf", "", X(1, .5) + N(0, .5), []),
    ("adm", "waf", "", X(1, .5) + N(.389, 1), [(330, 370)]),
    ("waf", "ui", "", X(1, .5) + N(0, .5), []),
    ("ui", "gw", "REST /v1/chat · /v1/documents", X(.5, 1) + N(.778, 0), [(610, 350), (400, 350)]),
    ("gw", "idp", "validate token", "dashed=1;startArrow=classic;" + X(.5, 1) + N(.5, 0), []),
    ("gw", "api", "/v1/chat", X(1, .3125) + N(0, .5), []),
    ("gw", "ing", "/v1/documents", X(1, .8) + N(0, .5), [(480, 464), (480, 610)]),
    ("api", "rr", "rerank", X(1, .2) + N(.5, 1), [(870, 392)]),
    ("api", "pgr", "hybrid search + version filter", X(1, .5) + N(0, .5), []),
    ("pgp", "pgr", "replication", "dashed=1;" + X(0, .5) + N(1, .5), []),
    ("api", "g_ai", "chat + query embeddings", X(.75, 0) + N(0, .5), [(702, 100)]),
    ("api", "mem", "load / save state per session", X(.9, 0) + N(.5, 0), [(737, 207), (1380, 207)]),
    ("api", "aud", "append-only audit record", X(.96, 0) + N(.5, 0), [(751, 224), (1542, 224)]),
    ("api", "redis", "cache", X(.5, 1) + N(.5, 0), [(645, 555), (1545, 555)]),
    ("ing", "pgp", "register version (pending)", X(.9, 0) + N(.75, 1), [(710, 530), (1420, 530)]),
    ("ing", "q", "enqueue", X(.6, 1) + N(.5, 1), [(650, 710), (1185, 710)]),
    ("ing", "obj", "store PDF", X(.3, 1) + N(.5, 1), [(590, 735), (1370, 735)]),
    ("q", "wrk", "", X(0, .5) + N(1, .5), []),
    ("wrk", "obj", "read PDF", "dashed=1;" + X(.5, 1) + N(.25, 1), [(890, 690), (1330, 690)]),
    ("wrk", "emb", "batch embed", X(.9, 0) + N(.5, 1), [(970, 192), (1495, 192)]),
    ("wrk", "pgp", "upsert chunks, activate version", X(.7, 0) + N(.5, 1), [(930, 505), (1380, 505)]),
]

out = ['<mxfile host="drawio"><diagram id="prod" name="Production architecture">',
       '<mxGraphModel dx="1600" dy="1000" grid="1" gridSize="10" guides="1" page="1" pageWidth="1680" pageHeight="980" math="0" shadow="0">',
       '<root><mxCell id="0"/><mxCell id="1" parent="0"/>']
for gid, label, x, y, w, h, fill, stroke in groups:
    out.append(f'<mxCell id="{gid}" value="{escape(label, {chr(34): "&quot;"})}" style="{GROUP}fillColor={fill};strokeColor={stroke};" vertex="1" parent="1">'
               f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
for nid, sty, label, x, y, w, h in nodes:
    out.append(f'<mxCell id="{nid}" value="{escape(label, {chr(34): "&quot;"})}" style="{STY[sty]}" vertex="1" parent="1">'
               f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
for i, (s, t, label, extra, pts) in enumerate(edges):
    style = ("edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;endArrow=classic;strokeColor=#555555;"
             "fontSize=11;labelBackgroundColor=#ffffff;jumpStyle=arc;jumpSize=8;" + extra)
    geo = '<mxGeometry relative="1" as="geometry">'
    if pts:
        geo += '<Array as="points">' + "".join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in pts) + "</Array>"
    geo += "</mxGeometry>"
    out.append(f'<mxCell id="e{i}" value="{escape(label, {chr(34): "&quot;"})}" style="{style}" edge="1" parent="1" source="{s}" target="{t}">{geo}</mxCell>')
out.append("</root></mxGraphModel></diagram></mxfile>")
open(sys.argv[1], "w").write("\n".join(out))
