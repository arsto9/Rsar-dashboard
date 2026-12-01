"""لوحة مركز العمليات الأمنية — كشف التسلل بالشبكات العصبية البيانية على CIC-IDS2017
شغّلها بـ: streamlit run app.py
الملفات المطلوبة بجوارها:
  timeline.csv , network_edges.csv.gz , alerts.csv , metrics.json   (من دفتر Kaggle النهائي)
  nids_model.joblib , demo_balanced.csv                             (اختيارية: صفحة فحص ملف)
"""
import os, json, time
from datetime import datetime, timezone
import numpy as np, pandas as pd
import networkx as nx
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="GNN-IDS · SOC", page_icon="🛡️", layout="wide")

# ------------------------------------------------------------------ الألوان والتسميات
COL = {"Benign": "#2ecc8f", "DoS_DDoS": "#ff3b5c", "PortScan": "#ffb020",
       "BruteForce": "#b16cff", "WebAttack": "#22b8ff", "Botnet": "#ff6ad5"}
AR = {"Benign": "طبيعي", "DoS_DDoS": "حجب خدمة DoS/DDoS", "PortScan": "فحص منافذ",
      "BruteForce": "تخمين كلمات مرور", "WebAttack": "هجوم ويب", "Botnet": "شبكة Botnet"}
ATTACKS = ["DoS_DDoS", "PortScan", "BruteForce", "WebAttack", "Botnet"]
SEV = {"DoS_DDoS": "CRIT", "Botnet": "CRIT", "BruteForce": "HIGH", "WebAttack": "HIGH", "PortScan": "MED",
       "Benign": "INFO"}
SEV_COL = {"CRIT": "#ff3b5c", "HIGH": "#ff7a45", "MED": "#ffb020", "INFO": "#2ecc8f"}
MODEL_AR = {"Rule (IP pair)": "قاعدة العنوانين (سطر واحد)", "Lookup (src,dst,port)": "جدول حفظ العناوين",
            "MLP": "MLP (بلا رسم بياني)", "XGBoost": "XGBoost", "E-GraphSAGE": "E-GraphSAGE",
            "Hybrid": "الهجين (XGBoost + GNN)"}
NEON = "#00ff9c"

# ------------------------------------------------------------------ التنسيق
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;800&family=JetBrains+Mono:wght@400;700&family=Orbitron:wght@600;800&display=swap');
:root { --neon:#00ff9c; --cyan:#22d3ff; --red:#ff3b5c; --amber:#ffb020; --line:#0f3a2e; --line2:#16324a;
        --panel:rgba(7,15,23,.92); --txt:#d7e3f4; --dim:#6f8ba6; --mono:'JetBrains Mono', monospace; }
html, body, [class*="css"], .stApp { font-family: 'Cairo', sans-serif; }
.stApp {
  background:
    linear-gradient(rgba(0,255,156,.035) 1px, transparent 1px) 0 0 / 36px 36px,
    linear-gradient(90deg, rgba(0,255,156,.035) 1px, transparent 1px) 0 0 / 36px 36px,
    radial-gradient(1200px 650px at 80% -15%, #0b2b2a 0%, #04070c 60%) fixed, #04070c;
}
.stApp::after { content:""; position:fixed; inset:0; pointer-events:none; z-index:999990;
  background: repeating-linear-gradient(0deg, rgba(0,0,0,.22) 0 1px, transparent 1px 3px); opacity:.35; }
header[data-testid="stHeader"] { background: rgba(4,7,12,.88); backdrop-filter: blur(6px); border-bottom: 1px solid #0f3a2e; }
footer, [data-testid="stDecoration"], [data-testid="stAppDeployButton"] { display:none !important; }
.block-container { padding-top: 2.2rem; }
[data-testid="stMarkdownContainer"], [data-testid="stSidebar"] { direction: rtl; text-align: right; }
h1, h2, h3 { letter-spacing: .2px; }
.mono { font-family: var(--mono); }

/* ---------- الشريط الجانبي */
[data-testid="stSidebar"] { background: linear-gradient(180deg, #02050a, #051019 70%, #02050a);
  border-left: 1px solid var(--line); box-shadow: -10px 0 40px rgba(0,255,156,.04); }
.brand { font-family: 'Orbitron', sans-serif; font-size: 27px; font-weight: 800; color: var(--neon); letter-spacing: 4px;
  text-shadow: 0 0 8px rgba(0,255,156,.75), 0 0 24px rgba(0,255,156,.35); direction: ltr; text-align: left; }
.brand-sub { font-family: var(--mono); font-size: 10.5px; color: var(--dim); letter-spacing: 1.2px; white-space: nowrap; direction: ltr; text-align: left; margin-top: -4px; }
.glitch { position: relative; display: inline-block; }
.glitch::before, .glitch::after { content: attr(data-t); position: absolute; left: 0; top: 0; width: 100%; }
.glitch::before { color: #ff3b5c; animation: g1 3.2s infinite steps(1); }
.glitch::after  { color: #22d3ff; animation: g2 3.2s infinite steps(1); }
@keyframes g1 { 0%,91%,100% { clip-path: inset(0 0 100% 0); transform: none; }
                92% { clip-path: inset(12% 0 58% 0); transform: translate(-3px,-1px); }
                95% { clip-path: inset(58% 0 18% 0); transform: translate(3px,1px); } }
@keyframes g2 { 0%,89%,100% { clip-path: inset(0 0 100% 0); transform: none; }
                90% { clip-path: inset(70% 0 6% 0); transform: translate(3px,0); }
                94% { clip-path: inset(22% 0 50% 0); transform: translate(-3px,1px); } }
[data-testid="stSidebar"] [role="radiogroup"] { gap: 3px; }
[data-testid="stSidebar"] [role="radiogroup"] label { width: 100%; padding: 8px 10px; border: 1px solid transparent;
  border-radius: 4px; margin: 0; transition: all .15s; }
[data-testid="stSidebar"] [role="radiogroup"] label:hover { border-color: var(--line); background: rgba(0,255,156,.05); }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { border-color: rgba(0,255,156,.45);
  background: linear-gradient(270deg, rgba(0,255,156,.14), transparent); box-shadow: inset -3px 0 0 var(--neon); }
.sys { font-family: var(--mono); font-size: 11.5px; line-height: 1.95; direction: ltr; text-align: left;
  border: 1px solid var(--line); background: rgba(0,0,0,.35); border-radius: 4px; padding: 10px 12px; color: #9fb9d0; }
.sys b { color: var(--neon); font-weight: 700; } .sys .k { color: var(--dim); }

/* ---------- شريط الحالة والعنوان */
.statusbar { display: flex; flex-wrap: wrap; gap: 6px 22px; font-family: var(--mono); font-size: 11.5px; color: var(--dim);
  direction: ltr; border: 1px solid var(--line); border-radius: 4px; padding: 7px 14px; margin-bottom: 12px;
  background: rgba(0,0,0,.45); letter-spacing: .6px; }
.statusbar b { color: var(--txt); font-weight: 700; } .statusbar .ok { color: var(--neon); } .statusbar .warn { color: var(--amber); }
.dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: var(--neon); margin-right: 6px;
  box-shadow: 0 0 8px var(--neon); animation: blink 1.4s infinite; vertical-align: middle; }
@keyframes blink { 50% { opacity: .25; } }
.hud { position: relative; border: 1px solid var(--line2); background: var(--panel); border-radius: 4px; }
.hud::before, .hud::after { content: ""; position: absolute; width: 14px; height: 14px; border: 2px solid var(--neon); pointer-events: none; }
.hud::before { top: -2px; right: -2px; border-left: none; border-bottom: none; }
.hud::after { bottom: -2px; left: -2px; border-right: none; border-top: none; }
.hero { padding: 16px 22px 14px; margin-bottom: 12px;
  background: linear-gradient(135deg, rgba(0,255,156,.07), rgba(34,211,255,.03) 60%, rgba(0,0,0,0)), var(--panel); }
.hero .term { font-family: var(--mono); font-size: 12.5px; color: var(--dim); direction: ltr; text-align: left; }
.hero .term .p { color: var(--neon); } .hero .term .c { color: #e8f6ff; }
.cur { display: inline-block; width: 8px; height: 15px; background: var(--neon); margin-left: 3px; vertical-align: -2px; animation: blink 1s steps(1) infinite; }
.hero h1 a, .hero [data-testid="stHeaderActionElements"] { display: none !important; }
.hero h1 { margin: 6px 0 0; font-size: 30px; font-weight: 800; color: #eafaff; text-shadow: 0 0 18px rgba(0,255,156,.18); }
.hero .sub { color: #7fa6c4; font-family: var(--mono); font-size: 12px; margin-top: 2px; direction: ltr; text-align: right; letter-spacing: .4px; }

/* ---------- شريط التنبيهات المتحرك */
.ticker { overflow: hidden; white-space: nowrap; border-top: 1px solid var(--line); border-bottom: 1px solid var(--line);
  background: rgba(255,59,92,.04); padding: 6px 0; margin: 4px 0 14px; direction: ltr; position: relative; }
.ticker .lbl { position: absolute; left: 0; top: 0; bottom: 0; z-index: 2; background: #1a0508; color: var(--red);
  font-family: var(--mono); font-weight: 700; font-size: 11.5px; padding: 6px 12px; letter-spacing: 1.5px;
  border-right: 1px solid rgba(255,59,92,.4); box-shadow: 8px 0 14px #04070c; }
.ticker .track { display: inline-block; padding-left: 100%; animation: tick 70s linear infinite;
  font-family: var(--mono); font-size: 12.5px; color: #b9cde0; }
.ticker .track span { margin-right: 38px; }
@keyframes tick { from { transform: translateX(0); } to { transform: translateX(-100%); } }

/* ---------- البطاقات */
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(128px, 1fr)); gap: 10px; margin: 6px 0 16px; direction: rtl; }
.kpi { position: relative; overflow: hidden; background: linear-gradient(180deg, rgba(9,20,30,.95), rgba(5,11,17,.95));
  border: 1px solid var(--line2); border-radius: 4px; padding: 11px 14px 9px; }
.kpi::before { content: ""; position: absolute; top: 0; left: 0; right: 0; height: 2px;
  background: linear-gradient(270deg, var(--c, #7fa6c4), transparent); }
.kpi .tag { font-family: var(--mono); font-size: 10px; color: var(--dim); letter-spacing: 1.8px; direction: ltr; text-align: right; }
.kpi .lbl { color: #9db7cf; font-size: 13px; }
.kpi .val { font-family: var(--mono); font-size: clamp(20px, 2.2vw, 27px); font-weight: 700; color: #e8f6ff; direction: ltr; text-align: right;
  text-shadow: 0 0 14px var(--g, rgba(232,246,255,.15)); }
.kpi.red { --c:#ff3b5c; --g:rgba(255,59,92,.45); } .kpi.red .val { color: #ff3b5c; }
.kpi.green { --c:#00ff9c; --g:rgba(0,255,156,.4); } .kpi.green .val { color: #00ff9c; }
.kpi.amber { --c:#ffb020; --g:rgba(255,176,32,.4); } .kpi.amber .val { color: #ffb020; }
.kpi.cyan { --c:#22d3ff; --g:rgba(34,211,255,.4); } .kpi.cyan .val { color: #22d3ff; }
.note { border-right: 3px solid var(--amber); background: rgba(255,176,32,.06); padding: 9px 14px; border-radius: 3px;
  color: #f3d9a6; font-size: 14px; direction: rtl; text-align: right; margin-bottom: 8px; }
.note .badge { font-family: var(--mono); font-size: 11px; font-weight: 700; color: #04070c; background: var(--amber);
  padding: 1px 7px; border-radius: 2px; margin-left: 8px; letter-spacing: 1px; }
.card { padding: 14px 18px; height: 100%; direction: rtl; text-align: right; }
.card h4 { margin: 0 0 6px; color: #e8f6ff; } .card p { color: #a9c2d8; margin: 0; font-size: 14.5px; }
.card .big { font-family: var(--mono); font-size: 25px; font-weight: 700; direction: ltr; text-align: right; }
.sec { display: flex; align-items: baseline; gap: 12px; margin: 22px 0 8px; padding-bottom: 6px;
  border-bottom: 1px solid var(--line); direction: rtl; }
.sec .t { font-size: 19px; font-weight: 800; color: #e8f6ff; }
.sec .tg { font-family: var(--mono); font-size: 11px; color: var(--neon); letter-spacing: 2px; direction: ltr; opacity: .8; }

/* ---------- مستوى التهديد */
.threat { padding: 12px 16px; margin-top: 6px; }
.threat .tg { font-family: var(--mono); font-size: 10.5px; color: var(--dim); letter-spacing: 2px; direction: ltr; text-align: right; }
.threat .lvl { font-family: 'Orbitron', var(--mono); font-size: 22px; font-weight: 800; letter-spacing: 2px; direction: ltr; text-align: right; margin: 2px 0 8px; }
.threat .segs { display: flex; gap: 5px; direction: ltr; margin-bottom: 8px; }
.threat .segs i { flex: 1; height: 9px; border-radius: 1px; }
.threat .ex { color: #9db7cf; font-size: 13px; }

/* ---------- قوائم أعلى المصادر */
.rank { font-family: var(--mono); font-size: 12.5px; direction: ltr; padding: 10px 14px; }
.rank .h { color: var(--dim); font-size: 10.5px; letter-spacing: 2px; margin-bottom: 6px; }
.rank .r { display: grid; grid-template-columns: 128px 1fr 58px; gap: 8px; align-items: center; margin: 4px 0; color: #cfe3f5; }
.rank .bar { height: 7px; background: #0c1a26; border-radius: 1px; overflow: hidden; }
.rank .bar i { display: block; height: 100%; }
.rank .n { text-align: right; color: var(--dim); }

/* ---------- الطرفية */
.termbox { border: 1px solid var(--line); border-radius: 5px; overflow: hidden; background: #020508; margin-bottom: 12px;
  box-shadow: 0 0 30px rgba(0,255,156,.05); }
.termbox .bar { background: #0a141e; padding: 6px 12px; font-family: var(--mono); font-size: 11.5px; color: var(--dim); direction: ltr; text-align: left; }
.termbox .bar i { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; vertical-align: -1px; }
.feed { font-family: var(--mono); font-size: 12.5px; padding: 10px 14px; direction: ltr; text-align: left; line-height: 1.85;
  color: #b9cde0; white-space: pre; overflow-x: auto; }
.sv { font-weight: 700; padding: 0 5px; border-radius: 2px; color: #04070c; }

/* ---------- خط المعالجة */
.pipe { display: flex; flex-wrap: wrap; gap: 8px; align-items: stretch; direction: ltr; margin: 8px 0 16px; }
.pipe .st { flex: 1 1 140px; border: 1px solid var(--line2); background: var(--panel); border-radius: 4px; padding: 9px 11px; }
.pipe .st .n { font-family: var(--mono); font-size: 10.5px; color: var(--neon); letter-spacing: 1.5px; }
.pipe .st .t { font-family: var(--mono); font-size: 13px; color: #e8f6ff; font-weight: 700; }
.pipe .st .d { font-size: 12.5px; color: #9db7cf; direction: rtl; text-align: right; }

/* ---------- عناصر Streamlit */
[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 4px; box-shadow: 0 0 24px rgba(0,255,156,.04); }
[data-testid="stPlotlyChart"] { border: 1px solid var(--line2); border-radius: 4px; background: rgba(3,8,14,.6); padding: 4px; }
.stButton > button { background: transparent; border: 1px solid var(--neon); color: var(--neon); font-family: var(--mono);
  letter-spacing: 1px; border-radius: 3px; }
.stButton > button:hover { background: rgba(0,255,156,.1); box-shadow: 0 0 14px rgba(0,255,156,.35); color: #eafff5; border-color: var(--neon); }
[data-baseweb="select"] > div { background: #050b12; border-color: var(--line2); font-family: var(--mono); }

/* ---------- شاشة الإقلاع */
.boot { position: fixed; inset: 0; z-index: 999999; background: #020406; display: flex; align-items: center; justify-content: center;
  pointer-events: none; animation: bootout 4s forwards; }
.boot .scr { font-family: var(--mono) !important; font-size: 13.5px; color: #9fb9d0; line-height: 1.9; margin: 0; padding: 0 18px;
  direction: ltr !important; text-align: left !important; unicode-bidi: isolate; }
.boot .l { display: block; opacity: 0; animation: fin .05s forwards; white-space: pre; direction: ltr !important;
  text-align: left !important; unicode-bidi: isolate; font-family: var(--mono) !important; }
.boot .ok { color: var(--neon); } .boot .wr { color: var(--amber); } .boot .lg { color: var(--neon); font-family: 'Orbitron'; font-size: 22px; letter-spacing: 5px; text-shadow: 0 0 12px rgba(0,255,156,.6); }
@keyframes fin { to { opacity: 1; } }
@keyframes bootout { 0%, 82% { opacity: 1; visibility: visible; } 100% { opacity: 0; visibility: hidden; } }

@media (max-width: 700px) { .hero h1 { font-size: 23px; } .kpi .val { font-size: 22px; } .rank .r { grid-template-columns: 110px 1fr 48px; } }
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ تحميل البيانات
@st.cache_data
def load_metrics():
    with open("metrics.json") as f:
        return json.load(f)


@st.cache_data
def load_timeline():
    t = pd.read_csv("timeline.csv", parse_dates=["minute"])
    for c in ATTACKS + ["Benign"]:
        for p in ["true_", "pred_"]:
            if p + c not in t:
                t[p + c] = 0
    t["day"] = t["minute"].dt.strftime("%A %d/%m")
    return t


@st.cache_data
def load_edges():
    return pd.read_csv("network_edges.csv.gz", parse_dates=["window"])


@st.cache_data
def load_alerts():
    a = pd.read_csv("alerts.csv", parse_dates=["time"])
    a["day"] = a["time"].dt.strftime("%A %d/%m")
    return a


REQUIRED = ["metrics.json", "timeline.csv", "network_edges.csv.gz", "alerts.csv"]
missing = [f for f in REQUIRED if not os.path.exists(f)]
if missing:
    st.error("ملفات البيانات غير موجودة بجوار app.py: " + "، ".join(missing) +
             "\n\nهذه الملفات تخرج من القسم 10 في دفتر Kaggle النهائي (dashboard.zip).")
    st.stop()

M, TL, ED, AL = load_metrics(), load_timeline(), load_edges(), load_alerts()
SUM = {r["model"]: r for r in M["summary"]}
h = SUM.get("Hybrid", {})
TOTAL = int(TL[[f"true_{c}" for c in ["Benign"] + ATTACKS]].sum().sum())


# ------------------------------------------------------------------ أدوات العرض
def html(s):
    st.markdown(s, unsafe_allow_html=True)


def fmt(x, d=3):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x + 1e-9:.{d}f}"


def kpi(label, value, cls="", tag=""):
    return (f'<div class="kpi {cls}"><div class="tag">{tag}</div><div class="lbl">{label}</div>'
            f'<div class="val">{value}</div></div>')


def sec(title, tag=""):
    html(f'<div class="sec"><span class="t">{title}</span><span class="tg">// {tag}</span></div>')


def statusbar():
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    html('<div class="statusbar">'
         '<span><i class="dot"></i><span class="ok">SENSOR ONLINE</span></span>'
         '<span>MODE <b class="warn">REPLAY</b></span>'
         '<span>ENGINE <b>HYBRID · XGB + E-GraphSAGE</b></span>'
         f'<span>MACRO-F1 <b class="ok">{fmt(h.get("macro_clean_mean"))}</b></span>'
         '<span>SOURCE <b>CIC-IDS2017 / TEST</b></span>'
         f'<span>SESSION <b>{now}</b></span></div>')


def header(title, sub, cmd):
    statusbar()
    html(f'<div class="hud hero"><div class="term"><span class="p">analyst@soc-gnn</span>:<span style="color:#22d3ff">~</span>$ '
         f'<span class="c">{cmd}</span><span class="cur"></span></div><h1>{title}</h1><div class="sub">{sub}</div></div>')


def dark(fig, h=420):
    grid = dict(gridcolor="rgba(0,255,156,.07)", zerolinecolor="rgba(0,255,156,.14)", linecolor="#0f3a2e")
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(2,6,11,.85)",
                      height=h, margin=dict(l=10, r=10, t=46, b=10),
                      font=dict(family="JetBrains Mono, Cairo, monospace", color="#b9cde0", size=12),
                      title_font=dict(family="Cairo, sans-serif", size=15, color="#e8f6ff"),
                      hoverlabel=dict(bgcolor="#03080d", bordercolor=NEON, font_family="JetBrains Mono"),
                      legend=dict(orientation="h", y=1.1, x=1, xanchor="right", bgcolor="rgba(0,0,0,0)"))
    fig.update_xaxes(**grid); fig.update_yaxes(**grid)
    return fig


def alert_line(r):
    s = SEV.get(r.pred, "INFO")
    mark = '<span style="color:#00ff9c">✔ TP</span>' if r.pred == r.true else (
        '<span style="color:#ffb020">✘ FP</span>' if r.true == "Benign" else '<span style="color:#9db7cf">≠ type</span>')
    return (f'<span style="color:#6f8ba6">{r.time:%Y-%m-%d %H:%M:%S}</span>  '
            f'<span class="sv" style="background:{SEV_COL[s]}">{s:<4}</span>  '
            f'<span style="color:{COL[r.pred]}">{r.pred:<10}</span>  '
            f'{r.src:>15} → {r.dst:<15}:{int(r.dport):<5}  conf={r.conf:.0%}  {mark}')


def termbox(title, body):
    return (f'<div class="termbox"><div class="bar"><i style="background:#ff5f57"></i><i style="background:#febc2e"></i>'
            f'<i style="background:#28c840"></i>&nbsp;{title}</div><div class="feed">{body}</div></div>')


REPLAY = ('<div class="note"><span class="badge">REPLAY</span>هذه <b>إعادة تشغيل</b> لبيانات مسجلة من CIC-IDS2017 '
          '(مجموعة الاختبار) مع تنبؤات النموذج الهجين الحقيقية عليها، وليست التقاطاً حياً لحركة الشبكة.</div>')

# ------------------------------------------------------------------ شاشة الإقلاع (مرة واحدة لكل جلسة)
if not st.session_state.get("booted"):
    st.session_state["booted"] = True
    lines = [("lg", "GNN-IDS"), ("", "graph neural network intrusion detection · v2.0"), ("", ""),
             ("ok", f"[  OK  ] mounting CIC-IDS2017 test set ......... {TOTAL:,} flows"),
             ("ok", "[  OK  ] building host graphs (5-min windows) ...... done"),
             ("ok", "[  OK  ] loading E-GraphSAGE  (2 layers, hidden 128)"),
             ("ok", "[  OK  ] loading XGBoost      (300 trees, depth 8)"),
             ("ok", "[  OK  ] hybrid ensemble armed (0.5 · XGB + 0.5 · GNN)"),
             ("wr", "[ WARN ] MODE=REPLAY  recorded traffic, not live capture"), ("", ""),
             ("ok", "&gt; SOC console ready_")]
    body = "".join(f'<span class="l {c}" dir="ltr" style="animation-delay:{.12 + i * .22:.2f}s">{t or "&nbsp;"}</span>'
                   for i, (c, t) in enumerate(lines))
    html(f'<div class="boot" dir="ltr"><div class="scr" dir="ltr">{body}</div></div>')

# ------------------------------------------------------------------ الشريط الجانبي
st.sidebar.markdown('<div class="brand"><span class="glitch" data-t="GNN-IDS">GNN-IDS</span></div>'
                    '<div class="brand-sub">SECURITY OPERATIONS CENTER</div>', unsafe_allow_html=True)
st.sidebar.markdown("كشف التسلل بالشبكات العصبية البيانية على **CIC-IDS2017**")
PAGE = st.sidebar.radio("القائمة", ["🛰️ مركز العمليات", "🕸️ خريطة الشبكة", "🚨 سجل التنبيهات",
                                    "⚖️ النتائج والمقارنة", "📂 فحص ملف", "ℹ️ عن المشروع"],
                        label_visibility="collapsed")
st.sidebar.markdown(
    '<div class="sys">'
    '<span class="k">status ....</span> <b>● ONLINE</b><br>'
    '<span class="k">mode ......</span> <b style="color:#ffb020">REPLAY</b><br>'
    '<span class="k">engine ....</span> HYBRID<br>'
    '<span class="k">  ├─ </span>XGBoost<br>'
    '<span class="k">  └─ </span>E-GraphSAGE<br>'
    f'<span class="k">macro-F1 ..</span> <b>{fmt(h.get("macro_clean_mean"))}</b><br>'
    f'<span class="k">window ....</span> {M.get("window", "5min")}<br>'
    f'<span class="k">seeds .....</span> {len(M.get("seeds", []))}<br>'
    f'<span class="k">flows .....</span> {TOTAL:,}'
    '</div>', unsafe_allow_html=True)
st.sidebar.caption("إشراف: زيد نضال خضير")

# ================================================================== 1. مركز العمليات
if PAGE.startswith("🛰️"):
    header("مركز العمليات الأمنية", "Edge-level flow classification · E-GraphSAGE + XGBoost · CIC-IDS2017 test set",
           "./gnn-ids --monitor --mode replay")
    html(REPLAY)

    top = AL[AL["pred"] != "Benign"].sort_values("conf", ascending=False).head(400)
    top = top.sample(min(18, len(top)), random_state=3).sort_values("time") if len(top) else top
    items = "".join(f'<span><b style="color:{SEV_COL[SEV[r.pred]]}">[{SEV[r.pred]}]</b> {r.time:%a %H:%M} '
                    f'<span style="color:{COL[r.pred]}">{r.pred}</span> {r.src} → {r.dst}:{int(r.dport)} '
                    f'<span style="color:#6f8ba6">{r.conf:.0%}</span></span>' for r in top.itertuples())
    html(f'<div class="ticker"><span class="lbl">▲ LIVE FEED</span><span class="track">{items}</span></div>')

    att_t = int(TL[[f"true_{c}" for c in ATTACKS]].sum().sum())
    att_p = int(TL[[f"pred_{c}" for c in ATTACKS]].sum().sum())
    html('<div class="kpis">' +
         kpi("اتصالات مُحللة", f"{TOTAL:,}", "cyan", "FLOWS ANALYZED") +
         kpi("هجمات حقيقية", f"{att_t:,}", "red", "GROUND TRUTH") +
         kpi("إنذارات النموذج", f"{att_p:,}", "amber", "ALERTS RAISED") +
         kpi("تحديد نوع الهجوم", fmt(h.get("macro_clean_mean")), "green", "MACRO-F1 · CLEAN") +
         kpi("كشف وجود الهجوم", fmt(h.get("detect_clean_mean")), "green", "DETECTION F1") +
         '</div>')

    days = list(dict.fromkeys(TL["day"]))
    c1, c2 = st.columns([2, 1])
    with c1:
        day = st.selectbox("اليوم", days, index=len(days) - 1)
    t = TL[TL["day"] == day]
    tot_d = t[[f"pred_{c}" for c in ["Benign"] + ATTACKS]].sum().sum()
    ratio = float(t[[f"pred_{c}" for c in ATTACKS]].sum().sum() / max(tot_d, 1))
    LV = [(.005, "LOW", "منخفض", "#00ff9c"), (.05, "GUARDED", "محروس", "#22d3ff"), (.2, "ELEVATED", "مرتفع", "#ffb020"),
          (.5, "HIGH", "عالٍ", "#ff7a45"), (9, "CRITICAL", "حرج", "#ff3b5c")]
    i = next(k for k, lv in enumerate(LV) if ratio < lv[0])
    segs = "".join(f'<i style="background:{LV[k][3] if k <= i else "#122130"};'
                   f'box-shadow:{"0 0 8px " + LV[k][3] if k <= i else "none"}"></i>' for k in range(5))
    with c2:
        html(f'<div class="hud threat"><div class="tg">THREAT LEVEL · {day.upper()}</div>'
             f'<div class="lvl" style="color:{LV[i][3]};text-shadow:0 0 14px {LV[i][3]}66">{LV[i][1]}</div>'
             f'<div class="segs">{segs}</div><div class="ex">{LV[i][2]}: النموذج صنّف {ratio:.1%} من اتصالات اليوم هجوماً</div></div>')

    fig = go.Figure()
    for c in ATTACKS:
        if t[f"pred_{c}"].sum() > 0:
            fig.add_trace(go.Scatter(x=t["minute"], y=t[f"pred_{c}"], name=f"{AR[c]} (النموذج)", stackgroup="p",
                                     mode="lines", line=dict(width=0.6, color=COL[c])))
    fig.add_trace(go.Scatter(x=t["minute"], y=t[[f"true_{c}" for c in ATTACKS]].sum(axis=1), name="الهجمات الحقيقية",
                             mode="lines", line=dict(color="#e8f6ff", width=1.4, dash="dot")))
    fig.update_layout(title="الهجمات لكل دقيقة: ما كشفه النموذج مقابل الحقيقة", yaxis_title="اتصالات / دقيقة")
    st.plotly_chart(dark(fig, 420), use_container_width=True, config={"displayModeBar": False})

    sec("خريطة التهديد ومصادره", "THREAT MATRIX · TOP TALKERS")
    c1, c2 = st.columns([3, 2])
    hr = t.assign(hour=t["minute"].dt.hour).groupby("hour")[[f"pred_{c}" for c in ATTACKS]].sum()
    if len(hr):
        z = np.log10(1 + hr.T.values)
        fh = go.Figure(go.Heatmap(z=z, x=[f"{x:02d}:00" for x in hr.index], y=[AR[c] for c in ATTACKS],
                                  customdata=hr.T.values, xgap=2, ygap=2, showscale=False,
                                  colorscale=[[0, "#06101a"], [.35, "#4a0f1f"], [.7, "#c2183c"], [1, "#ff5577"]],
                                  hovertemplate="%{y}<br>%{x}<br>%{customdata:,} اتصال<extra></extra>"))
        fh.update_layout(title="شدة الهجمات حسب الساعة (تنبؤات النموذج)")
        c1.plotly_chart(dark(fh, 330), use_container_width=True, config={"displayModeBar": False})

    ad = AL[(AL["day"] == day) & (AL["pred"] != "Benign")]
    if len(ad) == 0:
        ad = AL[AL["pred"] != "Benign"]

    def rank(series, title, color):
        vc = series.value_counts().head(6)
        rows = "".join(f'<div class="r"><span>{ip}</span><span class="bar"><i style="width:{100 * n / vc.iloc[0]:.0f}%;'
                       f'background:{color};box-shadow:0 0 6px {color}"></i></span><span class="n">{n:,}</span></div>'
                       for ip, n in vc.items())
        return f'<div class="hud rank"><div class="h">{title}</div>{rows}</div>'

    with c2:
        html(rank(ad["src"], "TOP SOURCES · ALERTS", "#ff3b5c"))
        html('<div style="height:8px"></div>')
        html(rank(ad["dst"], "TOP TARGETS · ALERTS", "#22d3ff"))

    sec("ملخص الأسبوع", "WEEKLY SUMMARY")
    c1, c2 = st.columns(2)
    by_t = pd.Series({AR[c]: int(TL[f"true_{c}"].sum()) for c in ATTACKS})
    by_p = pd.Series({AR[c]: int(TL[f"pred_{c}"].sum()) for c in ATTACKS})
    f2 = go.Figure()
    f2.add_bar(y=by_t.index, x=by_t.values, orientation="h", name="حقيقي", marker_color="#2a4157")
    f2.add_bar(y=by_p.index, x=by_p.values, orientation="h", name="النموذج", marker_color=[COL[c] for c in ATTACKS])
    f2.update_layout(title="عدد الاتصالات لكل نوع هجوم", barmode="group", xaxis_type="log")
    c1.plotly_chart(dark(f2, 340), use_container_width=True, config={"displayModeBar": False})

    rows = [(MODEL_AR.get(k, k), SUM[k].get("macro_clean_mean")) for k in
            ["MLP", "XGBoost", "E-GraphSAGE", "Hybrid"] if k in SUM]
    f3 = go.Figure(go.Bar(x=[r[1] for r in rows], y=[r[0] for r in rows], orientation="h",
                          marker_color=["#2a4157", "#22b8ff", "#b16cff", NEON][:len(rows)],
                          text=[fmt(r[1]) for r in rows], textposition="outside"))
    f3.update_layout(title="تحديد نوع الهجوم: Macro-F1 النظيف (متوسط 3 بذور)", xaxis_range=[0.8, 1.0])
    c2.plotly_chart(dark(f3, 340), use_container_width=True, config={"displayModeBar": False})

# ================================================================== 2. خريطة الشبكة
elif PAGE.startswith("🕸️"):
    header("خريطة الشبكة", "Nodes = IP hosts · Edges = flows (aggregated per pair) · colored by model prediction",
           "./gnn-ids --graph --window 5min")
    html(REPLAY)
    st.markdown("كل **نقطة** جهاز، وكل **خط** اتصالات بين جهازين خلال نافذة 5 دقائق. هذا بالضبط الرسم البياني "
                "الذي يراه نموذج E-GraphSAGE، ولون الخط هو قراره.")

    win = ED.groupby("window")["att_true"].sum().astype(int).rename("att").reset_index()
    mains = (ED[ED["true"] != "Benign"].groupby(["window", "true"])["att_true"].sum()
             .reset_index().sort_values("att_true").drop_duplicates("window", keep="last")
             .set_index("window")["true"])
    win["main"] = win["window"].map(mains).fillna("Benign")
    only_att = st.toggle("اعرض النوافذ التي فيها هجمات فقط", value=True)
    w = win[win["att"] > 0] if only_att and (win["att"] > 0).any() else win
    labels = {r.window: f"{r.window:%a %d/%m  %H:%M}  ·  {AR[r.main]}" + (f"  ({r.att:,})" if r.att else "")
              for r in w.itertuples()}
    keys = list(labels)
    first_bot = next((i for i, r in enumerate(w.itertuples()) if r.main == "Botnet"), 0)
    c1, c2 = st.columns([3, 2])
    pick = c1.selectbox("النافذة الزمنية", keys, index=first_bot, format_func=labels.get)
    color_by = c2.radio("لوّن الخطوط حسب", ["قرار النموذج", "التسمية الحقيقية"], horizontal=True)
    key = "pred" if color_by == "قرار النموذج" else "true"

    e = ED[ED["window"] == pick].copy()
    G = nx.Graph()
    for r in e.itertuples():
        G.add_edge(r.src, r.dst, weight=float(np.log1p(r.n)))
    pos = nx.spring_layout(G, seed=7, k=1.2 / np.sqrt(max(G.number_of_nodes(), 1)), iterations=60)

    a = e[(e["att_true"] > 0) | (e["att_pred"] > 0)].sort_values("n", ascending=False)
    html('<div class="kpis">' +
         kpi("أجهزة في النافذة", f"{G.number_of_nodes():,}", "cyan", "NODES") +
         kpi("أزواج اتصال", f"{len(e):,}", "", "EDGES") +
         kpi("هجوم (الحقيقة)", f"{int(e['att_true'].sum()):,}", "red", "MALICIOUS · TRUTH") +
         kpi("هجوم (النموذج)", f"{int(e['att_pred'].sum()):,}", "amber", "MALICIOUS · MODEL") +
         kpi("أزواج متورطة", f"{len(a):,}", "", "HOSTILE PAIRS") + '</div>')

    fig = go.Figure()
    for c in ["Benign"] + ATTACKS:
        sub = e[e[key] == c]
        if sub.empty:
            continue
        if c == "Benign":
            xs, ys = [], []
            for r in sub.itertuples():
                (x0, y0), (x1, y1) = pos[r.src], pos[r.dst]
                xs += [x0, x1, None]; ys += [y0, y1, None]
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=AR[c], hoverinfo="skip",
                                     line=dict(color=COL[c], width=1), opacity=.28))
        else:   # خطوط الهجوم: هالة متوهجة + خط، وسُمكها حسب عدد الاتصالات
            for i, r in enumerate(sub.itertuples()):
                (x0, y0), (x1, y1) = pos[r.src], pos[r.dst]
                wd = 2 + 2.2 * np.log10(1 + r.n)
                fig.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines", showlegend=False, hoverinfo="skip",
                                         legendgroup=c, line=dict(color=COL[c], width=wd * 3.2), opacity=.13))
                fig.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines", name=AR[c],
                                         showlegend=(i == 0), legendgroup=c, hoverinfo="skip",
                                         line=dict(color=COL[c], width=wd), opacity=.95))
        mx = [(pos[r.src][0] + pos[r.dst][0]) / 2 for r in sub.itertuples()]
        my = [(pos[r.src][1] + pos[r.dst][1]) / 2 for r in sub.itertuples()]
        tip = [f"{r.src} → {r.dst}<br>اتصالات: {r.n:,}<br>النموذج: {AR[r.pred]} ({r.conf:.0%})<br>الحقيقة: {AR[r.true]}"
               for r in sub.itertuples()]
        fig.add_trace(go.Scatter(x=mx, y=my, mode="markers", marker=dict(size=7, color=COL[c], opacity=0),
                                 hovertext=tip, hoverinfo="text", showlegend=False))
    deg = dict(G.degree())
    nodes = list(G.nodes())
    hot = set(e.loc[e["att_pred"] + e["att_true"] > 0, "src"]) | set(e.loc[e["att_pred"] + e["att_true"] > 0, "dst"])
    hn = [n for n in nodes if n in hot]
    if hn:   # هالة حول الأجهزة المتورطة
        fig.add_trace(go.Scatter(x=[pos[n][0] for n in hn], y=[pos[n][1] for n in hn], mode="markers", hoverinfo="skip",
                                 showlegend=False, marker=dict(size=[30 + 5 * np.sqrt(deg[n]) for n in hn],
                                                               color="#ff3b5c", opacity=.14)))
    fig.add_trace(go.Scatter(
        x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers+text",
        text=[n if (deg[n] >= 6 or n in hot) else "" for n in nodes], textposition="top center",
        textfont=dict(family="JetBrains Mono", size=10, color="#cfe3f5"),
        marker=dict(size=[8 + 2.2 * np.sqrt(deg[n]) for n in nodes],
                    color=["#ff3b5c" if n in hot else "#1d3a55" for n in nodes],
                    line=dict(color=["#ffd0d8" if n in hot else "#4f7ea6" for n in nodes], width=1)),
        hovertext=[f"{n}<br>اتصال بـ {deg[n]} جهاز" for n in nodes], hoverinfo="text", showlegend=False))
    fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
    fig.update_layout(title=f"{pick:%A %d/%m  %H:%M}  ·  {G.number_of_nodes()} جهاز  ·  {len(e)} زوج اتصال")
    st.plotly_chart(dark(fig, 640), use_container_width=True, config={"displayModeBar": False})
    if ((e["src"] == "172.16.0.1") & (e["dst"] == "192.168.10.50") & (e["att_true"] > 0)).any():
        html('<div class="note">🎯 لاحظ الخط السميك بين الجدار الناري <span class="mono">172.16.0.1</span> '
             'وخادم الويب <span class="mono">192.168.10.50</span>: كل هجمات DoS وفحص المنافذ والتخمين وهجمات الويب '
             'تمر من هذا الزوج وحده. هذا هو "الطريق المختصر" في البيانات، ولذلك أخفينا العناوين عن النموذج.</div>')
    elif (e["dst"] == "205.174.165.73").any() and (e["att_true"] > 0).any():
        html('<div class="note">🤖 أجهزة داخلية متعددة تتصل بنفس الجهاز الخارجي <span class="mono">205.174.165.73</span> '
             '(جهاز تحكم Botnet). هذا النمط لا يظهر في اتصال واحد، بل في شكل الرسم البياني كله، '
             'ولذلك يتفوق النموذج البياني هنا.</div>')

    if len(a):
        sec("الأزواج المتورطة", "HOSTILE EDGES")
        show = a[["src", "dst", "n", "att_true", "att_pred", "pred", "true", "conf"]].head(40).copy()
        show.columns = ["المصدر", "الوجهة", "اتصالات", "هجوم (حقيقة)", "هجوم (النموذج)", "قرار النموذج", "الحقيقة", "الثقة"]
        st.dataframe(show, use_container_width=True, hide_index=True)

# ================================================================== 3. سجل التنبيهات
elif PAGE.startswith("🚨"):
    header("سجل التنبيهات", "Alert feed · hybrid model · replay of recorded test traffic", "tail -f /var/log/gnn-ids/alerts.log")
    html(REPLAY)
    c1, c2 = st.columns([3, 2])
    cls = c1.multiselect("أنواع الهجوم", ATTACKS, default=ATTACKS, format_func=lambda c: AR[c])
    th = c2.slider("أقل ثقة لإظهار التنبيه", 0.3, 0.99, 0.6, 0.01)
    a = AL[AL["pred"].isin(cls) & (AL["conf"] >= th)].sort_values("time")
    ok = (a["pred"] == a["true"]).mean() if len(a) else np.nan
    crit = int(a["pred"].map(SEV).eq("CRIT").sum())
    html('<div class="kpis">' + kpi("تنبيهات", f"{len(a):,}", "amber", "ALERTS") +
         kpi("حرجة", f"{crit:,}", "red", "SEVERITY · CRIT") +
         kpi("صحيحة (نفس النوع الحقيقي)", f"{ok:.0%}" if len(a) else "—", "green", "TRUE POSITIVE") +
         kpi("إنذارات كاذبة (الحقيقة طبيعي)", f"{(a['true'] == 'Benign').sum():,}", "", "FALSE POSITIVE") + "</div>")

    c1, c2, c3 = st.columns([2, 2, 1])
    n = c1.slider("عدد التنبيهات في المحاكاة", 10, 200, 40)
    speed = c2.slider("السرعة (ثانية بين تنبيه وآخر)", 0.02, 0.5, 0.08)
    c3.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
    go_btn = c3.button("▶ RUN REPLAY", use_container_width=True)
    box = st.empty()
    if go_btn and len(a):
        rs = int(time.time()) % 1000   # عيّنة متوازنة: حصة متساوية لكل نوع هجوم، ثم ترتيب زمني
        k = max(1, n // max(a["pred"].nunique(), 1))
        sample = pd.concat([g.sample(min(k, len(g)), random_state=rs) for _, g in a.groupby("pred")]).sort_values("time")
        bar = st.progress(0)
        log = []
        for i, r in enumerate(sample.itertuples()):
            log.insert(0, alert_line(r))
            box.markdown(termbox(f"alerts.log — streaming {i + 1}/{len(sample)}",
                                 "<br>".join(log[:18]) + '<br><span class="cur"></span>'), unsafe_allow_html=True)
            bar.progress((i + 1) / len(sample))
            time.sleep(speed)
    else:
        last = a.groupby("pred").tail(3).sort_values("time", ascending=False).head(14)
        box.markdown(termbox("alerts.log — latest per attack type · press RUN REPLAY to stream",
                             "<br>".join(alert_line(r) for r in last.itertuples()) + '<br><span class="cur"></span>'
                             if len(last) else "no alerts match the filter"), unsafe_allow_html=True)

    sec("سجل كامل", "ALERT TABLE · LAST 300")
    show = a.tail(300).iloc[::-1].copy()
    show.insert(1, "sev", show["pred"].map(SEV))
    show["pred"] = show["pred"].map(AR); show["true"] = show["true"].map(AR)
    show = show[["time", "sev", "src", "dst", "dport", "pred", "true", "conf"]]
    show.columns = ["الوقت", "الخطورة", "المصدر", "الوجهة", "المنفذ", "قرار النموذج", "الحقيقة", "الثقة"]
    st.dataframe(show, use_container_width=True, hide_index=True)

# ================================================================== 4. النتائج
elif PAGE.startswith("⚖️"):
    header("النتائج والمقارنة", "Temporal split · 3 seeds · test set opened once", "./evaluate --split test --seeds 0,1,2")
    st.markdown("كل الأرقام على **مجموعة الاختبار** (آخر 28% من كل هجوم زمنياً)، متوسط ثلاث بذور. "
                "**النظيف** = بعد استبعاد اتصالات Botnet التي وقعت بعد انتهاء الهجوم الرسمي.")
    order = ["Rule (IP pair)", "Lookup (src,dst,port)", "MLP", "XGBoost", "E-GraphSAGE", "Hybrid"]
    rows = []
    for k in order:
        if k in SUM:
            s = SUM[k]
            rows.append([MODEL_AR[k], fmt(s.get("macro_full_mean")), fmt(s.get("macro_clean_mean")),
                         fmt(s.get("detect_clean_mean"), 4), fmt(s.get("dos_R_mean"), 2), fmt(s.get("bot_F1_mean"), 2)])
    sec("مقارنة النماذج", "MODEL BENCHMARK")
    st.dataframe(pd.DataFrame(rows, columns=["النموذج", "نوع الهجوم (أصلي)", "نوع الهجوم (نظيف)",
                                             "كشف وجود الهجوم", "كشف DoS", "Botnet F1"]),
                 use_container_width=True, hide_index=True)

    r, x, gnn = SUM.get("Rule (IP pair)", {}), SUM.get("XGBoost", {}), SUM.get("E-GraphSAGE", {})
    c1, c2, c3 = st.columns(3)
    c1.markdown(f'<div class="hud card"><h4>🎯 الطريق المختصر</h4><div class="big" style="color:#ffb020">'
                f'{fmt(r.get("detect_clean_mean"), 4)}</div><p>قاعدة من سطر واحد تحفظ عنوانين تكشف وجود الهجوم '
                f'أفضل من كل النماذج. لذلك المعيار الحقيقي هو تحديد <b>نوع</b> الهجوم.</p></div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="hud card"><h4>🕸️ فائدة الرسم البياني</h4><div class="big" style="color:#ff6ad5">'
                f'{fmt(x.get("bot_F1_mean"), 2)} → {fmt(h.get("bot_F1_mean"), 2)}</div><p>Botnet F1 من XGBoost إلى الهجين: '
                f'الرسم البياني يرى أجهزة متعددة تتصل بنفس جهاز التحكم، فيقلّ الإنذار الكاذب.</p></div>', unsafe_allow_html=True)
    c3.markdown(f'<div class="hud card"><h4>⚠️ الخطأ الجماعي</h4><div class="big" style="color:#ff3b5c">'
                f'{fmt(x.get("dos_R_mean"), 2)} → {fmt(gnn.get("dos_R_mean"), 2)}</div><p>كشف DoS من XGBoost إلى GNN: '
                f'النموذج البياني يخطئ في دقائق كاملة معاً عند نهايات الهجمات، لأن الاتصالات تشترك في السياق.</p></div>',
                unsafe_allow_html=True)

    sec("مصفوفة الالتباس و Precision / Recall لكل فئة (البذرة 0، تقييم نظيف)", "CONFUSION MATRIX")
    classes = M["classes"]
    names = list(M["confusion"])
    pick = st.radio("النموذج", names, horizontal=True, index=len(names) - 1,
                    format_func=lambda k: MODEL_AR.get(k, k))
    rep = M["reports"][pick]
    acc, mac = rep.get("accuracy_clean", float("nan")), rep.get("macro avg", {}).get("f1-score", float("nan"))
    html('<div class="kpis">' + kpi("Accuracy", f"{acc:.4f}", "cyan", "ACCURACY") +
         kpi("Macro-F1", f"{mac:.4f}", "green", "MACRO-F1") + "</div>")
    c1, c2 = st.columns([3, 2])
    cm = np.array(M["confusion"][pick]); norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    f = go.Figure(go.Heatmap(z=norm, x=classes, y=classes, colorscale=[[0, "#050b12"], [.5, "#00804e"], [1, NEON]],
                             showscale=False, text=cm, texttemplate="%{text:,}", textfont=dict(size=15),
                             xgap=2, ygap=2,
                             hovertemplate="حقيقي %{y}<br>متوقع %{x}<br>%{text:,}<extra></extra>"))
    f.update_layout(xaxis_title="المتوقع", yaxis_title="الحقيقي", yaxis_autorange="reversed",
                    xaxis=dict(tickangle=0, side="bottom"))
    c1.plotly_chart(dark(f, 520), use_container_width=True, config={"displayModeBar": False})
    c2.dataframe(pd.DataFrame([[c, rep[c]["precision"], rep[c]["recall"], rep[c]["f1-score"], int(rep[c]["support"])]
                               for c in classes], columns=["الفئة", "Precision", "Recall", "F1", "العدد"]).round(4),
                 use_container_width=True, hide_index=True)
    st.caption("Accuracy تقارب 99% لكل النماذج لأن أغلب الحركة طبيعية، فلا تميّز بينها: XGBoost صاحب أعلى Accuracy "
               "هو صاحب أدنى Macro-F1. لذلك المقياس الأساسي Macro-F1.")

# ================================================================== 5. فحص ملف
elif PAGE.startswith("📂"):
    header("فحص ملف اتصالات", "Tabular XGBoost model (phase 1) · CICIDS2017 MachineLearningCVE columns",
           "./scan --file upload.csv")
    st.markdown("هذه الصفحة تستعمل **النموذج الجدولي من المرحلة الأولى** لفحص ملف CSV بأعمدة CICIDS2017. "
                "نموذج الـGNN يحتاج عناوين الأجهزة والوقت لبناء الرسم البياني، فيُعرض في صفحة خريطة الشبكة.")
    if not os.path.exists("nids_model.joblib"):
        st.warning("الملف nids_model.joblib غير موجود بجوار app.py.")
    else:
        import joblib

        @st.cache_resource
        def load_model():
            art = joblib.load("nids_model.joblib")
            return art["model"], art["features"], list(art["label_encoder"].classes_)

        model, FEATS, CLS = load_model()
        src = None
        up = st.file_uploader("ارفع ملف CSV", type="csv")
        if up is not None:
            src = pd.read_csv(up, low_memory=False)
        elif os.path.exists("demo_balanced.csv") and st.button("▶ جرّب عيّنة تجريبية"):
            src = pd.read_csv("demo_balanced.csv", low_memory=False)
        if src is not None:
            src.columns = src.columns.str.strip()
            miss = [c for c in FEATS if c not in src.columns]
            if miss:
                st.error(f"ينقص الملف {len(miss)} عموداً، مثل: {miss[:5]}")
            else:
                Xf = (src[FEATS].apply(pd.to_numeric, errors="coerce")
                      .replace([np.inf, -np.inf], np.nan).fillna(0).astype("float32"))
                pr = model.predict_proba(Xf)
                src["Prediction"] = np.array(CLS)[pr.argmax(1)]
                src["Confidence"] = pr.max(1).round(3)
                vc = src["Prediction"].value_counts()
                html('<div class="kpis">' + kpi("سجلات", f"{len(src):,}", "cyan", "RECORDS") +
                     kpi("مشبوهة", f"{int((src['Prediction'] != 'Benign').sum()):,}", "red", "SUSPICIOUS") + "</div>")
                f = go.Figure(go.Bar(x=vc.index, y=vc.values, marker_color=[COL.get(c, "#22b8ff") for c in vc.index]))
                f.update_layout(title="توزيع التنبؤات", yaxis_type="log")
                st.plotly_chart(dark(f, 360), use_container_width=True, config={"displayModeBar": False})
                st.dataframe(src[src["Prediction"] != "Benign"][["Prediction", "Confidence"] +
                             [c for c in ["Destination Port", "Flow Duration"] if c in src]].head(300),
                             use_container_width=True)

# ================================================================== 6. عن المشروع
else:
    header("عن المشروع", "Graph Neural Network-Based NIDS · Edge-Level Flow Classification · CIC-IDS2017", "cat README.md")
    sec("خط المعالجة", "PIPELINE")
    steps = [("01", "DATA", "CIC-IDS2017 بالعناوين والوقت: 2,830,743 اتصالاً"),
             ("02", "TIME FIX", "تصحيح الوقت والتحقق منه مقابل الجدول الرسمي"),
             ("03", "SPLIT", "تقسيم زمني داخل كل هجوم: 60 / 10 / 28 وفاصل 2%"),
             ("04", "GRAPH", "رسم لكل 5 دقائق: الأجهزة عُقد والاتصالات حواف"),
             ("05", "E-GraphSAGE", "طبقتان، العناوين مخفية عن النموذج"),
             ("06", "HYBRID", "متوسط احتمالات XGBoost و GNN")]
    html('<div class="pipe">' + "".join(f'<div class="st"><div class="n">STEP {a} ▸</div><div class="t">{b}</div>'
                                         f'<div class="d">{c}</div></div>' for a, b, c in steps) + '</div>')
    st.markdown("""
**الفكرة:** نمثّل الشبكة رسماً بيانياً: **الأجهزة عُقد** و**الاتصالات حواف**، ويصنّف نموذج **E-GraphSAGE** كل اتصال
إلى طبيعي أو أحد خمسة أنواع هجوم، مستفيداً من شكل الاتصالات حول كل جهاز.

**المقارنة:** مع XGBoost وMLP وقاعدة العنوانين وجدول الحفظ، على ثلاث بذور، والاختبار يُفتح مرة واحدة.

**أهم النتائج:** الهجين يبلغ Macro-F1 ≈ 0.98 في تحديد نوع الهجوم؛ الرسم البياني يفيد في Botnet ويضر في نهايات DoS؛
و89% من اتصالات Botnet في الاختبار وقعت بعد انتهاء الهجوم رسمياً (مشكلة تسمية في البيانات).

**القيود:** مجموعة بيانات واحدة من 2017، والعرض هنا إعادة تشغيل لبيانات مسجلة وليس التقاطاً حياً.

إشراف: زيد نضال خضير
""")
    tv = pd.DataFrame(M.get("time_validation", []))
    if len(tv):
        tv.columns = ["الهجوم", "العدد", "أول وقت", "آخر وقت", "الوقت الرسمي", "% داخل الوقت الرسمي"]
        sec("التحقق من تصحيح الوقت مقابل الجدول الرسمي", "TIME VALIDATION")
        st.dataframe(tv, use_container_width=True, hide_index=True)
