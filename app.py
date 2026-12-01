"""لوحة مركز العمليات الأمنية — كشف التسلل بالشبكات العصبية البيانية على CIC-IDS2017
شغّلها بـ: streamlit run app.py
الملفات المطلوبة بجوارها:
  timeline.csv , network_edges.csv.gz , alerts.csv , metrics.json   (من دفتر Kaggle النهائي)
  nids_model.joblib , demo_balanced.csv                             (اختيارية: صفحة فحص ملف)
"""
import os, json, time
import numpy as np, pandas as pd
import networkx as nx
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="GNN-IDS · SOC", page_icon="🛡️", layout="wide")

# ------------------------------------------------------------------ الألوان والتنسيق
COL = {"Benign": "#2ecc8f", "DoS_DDoS": "#ff3b5c", "PortScan": "#ffb020",
       "BruteForce": "#b16cff", "WebAttack": "#22b8ff", "Botnet": "#ff6ad5"}
AR = {"Benign": "طبيعي", "DoS_DDoS": "حجب خدمة DoS/DDoS", "PortScan": "فحص منافذ",
      "BruteForce": "تخمين كلمات مرور", "WebAttack": "هجوم ويب", "Botnet": "شبكة Botnet"}
ATTACKS = ["DoS_DDoS", "PortScan", "BruteForce", "WebAttack", "Botnet"]
MODEL_AR = {"Rule (IP pair)": "قاعدة العنوانين (سطر واحد)", "Lookup (src,dst,port)": "جدول حفظ العناوين",
            "MLP": "MLP (بلا رسم بياني)", "XGBoost": "XGBoost", "E-GraphSAGE": "E-GraphSAGE",
            "Hybrid": "الهجين (XGBoost + GNN)"}

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;800&family=JetBrains+Mono:wght@400;700&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Cairo', sans-serif; }
.stApp { background: radial-gradient(1200px 600px at 85% -10%, #10233d 0%, #070b12 55%) fixed; }
[data-testid="stMarkdownContainer"], [data-testid="stSidebar"] { direction: rtl; text-align: right; }
[data-testid="stSidebar"] { background: #060a10; border-left: 1px solid #12324a; }
h1, h2, h3 { letter-spacing: .2px; }
.mono { font-family: 'JetBrains Mono', monospace; }
.hero { border: 1px solid #12324a; border-radius: 14px; padding: 18px 22px; margin-bottom: 14px;
        background: linear-gradient(135deg, rgba(0,255,156,.06), rgba(34,184,255,.04)); }
.hero h1 { margin: 0; font-size: 30px; font-weight: 800; color: #e8f6ff; }
.hero .sub { color: #7fa6c4; font-family: 'JetBrains Mono', monospace; font-size: 13px; margin-top: 4px; direction: ltr; text-align: right; }
.pulse { display: inline-block; width: 10px; height: 10px; border-radius: 50%; background: #00ff9c;
         box-shadow: 0 0 0 0 rgba(0,255,156,.7); animation: pulse 1.6s infinite; margin-left: 8px; }
@keyframes pulse { 0% {box-shadow: 0 0 0 0 rgba(0,255,156,.6);} 70% {box-shadow: 0 0 0 12px rgba(0,255,156,0);} 100% {box-shadow: 0 0 0 0 rgba(0,255,156,0);} }
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin: 6px 0 16px; direction: rtl; }
.kpi { background: #0b1320; border: 1px solid #16324a; border-radius: 12px; padding: 14px 16px; }
.kpi .lbl { color: #7fa6c4; font-size: 13px; }
.kpi .val { font-family: 'JetBrains Mono', monospace; font-size: 28px; font-weight: 700; color: #e8f6ff; direction: ltr; text-align: right; }
.kpi.red .val { color: #ff3b5c; } .kpi.green .val { color: #00ff9c; } .kpi.amber .val { color: #ffb020; }
.note { border-right: 3px solid #ffb020; background: rgba(255,176,32,.07); padding: 10px 14px; border-radius: 8px;
        color: #f3d9a6; font-size: 14px; direction: rtl; text-align: right; }
.card { background: #0b1320; border: 1px solid #16324a; border-radius: 12px; padding: 14px 18px; height: 100%; direction: rtl; text-align: right; }
.card h4 { margin: 0 0 6px; color: #e8f6ff; } .card p { color: #a9c2d8; margin: 0; font-size: 14.5px; }
.card .big { font-family: 'JetBrains Mono', monospace; font-size: 24px; font-weight: 700; direction: ltr; text-align: right; }
.feed { font-family: 'JetBrains Mono', monospace; font-size: 13px; background: #05080d; border: 1px solid #12324a;
        border-radius: 10px; padding: 10px 14px; direction: ltr; text-align: left; line-height: 1.75; }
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
    e = pd.read_csv("network_edges.csv.gz", parse_dates=["window"])
    return e


@st.cache_data
def load_alerts():
    return pd.read_csv("alerts.csv", parse_dates=["time"])


REQUIRED = ["metrics.json", "timeline.csv", "network_edges.csv.gz", "alerts.csv"]
missing = [f for f in REQUIRED if not os.path.exists(f)]
if missing:
    st.error("ملفات البيانات غير موجودة بجوار app.py: " + "، ".join(missing) +
             "\n\nهذه الملفات تخرج من القسم 10 في دفتر Kaggle النهائي (dashboard.zip).")
    st.stop()

M, TL, ED, AL = load_metrics(), load_timeline(), load_edges(), load_alerts()
SUM = {r["model"]: r for r in M["summary"]}


def kpi(label, value, cls=""):
    return f'<div class="kpi {cls}"><div class="lbl">{label}</div><div class="val">{value}</div></div>'


def header(title, sub):
    st.markdown(f'<div class="hero"><h1><span class="pulse"></span>{title}</h1><div class="sub">{sub}</div></div>',
                unsafe_allow_html=True)


def dark(fig, h=420):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#0b1320",
                      height=h, margin=dict(l=10, r=10, t=40, b=10),
                      font=dict(family="Cairo, sans-serif", color="#d7e3f4"),
                      legend=dict(orientation="h", y=1.08, x=1, xanchor="right"))
    return fig


def fmt(x, d=3):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


REPLAY = ('<div class="note">⚠️ هذه <b>إعادة تشغيل</b> لبيانات مسجلة من CIC-IDS2017 (مجموعة الاختبار) '
          'مع تنبؤات النموذج الهجين الحقيقية عليها، وليست التقاطاً حياً لحركة الشبكة.</div>')

# ------------------------------------------------------------------ الشريط الجانبي
st.sidebar.markdown("## 🛡️ GNN-IDS")
st.sidebar.markdown("كشف التسلل بالشبكات العصبية البيانية<br>على **CIC-IDS2017**", unsafe_allow_html=True)
PAGE = st.sidebar.radio("القائمة", ["🛰️ مركز العمليات", "🕸️ خريطة الشبكة", "🚨 سجل التنبيهات",
                                    "⚖️ النتائج والمقارنة", "📂 فحص ملف", "ℹ️ عن المشروع"])
h = SUM.get("Hybrid", {})
st.sidebar.markdown("---")
st.sidebar.markdown(f"**النموذج:** الهجين (XGBoost + E-GraphSAGE)<br>"
                    f"**Macro-F1 (نظيف):** `{fmt(h.get('macro_clean_mean'))}`<br>"
                    f"**نافذة الرسم:** `{M.get('window', '5min')}` · **بذور:** `{len(M.get('seeds', []))}`",
                    unsafe_allow_html=True)

# ================================================================== 1. مركز العمليات
if PAGE.startswith("🛰️"):
    header("مركز العمليات الأمنية", "Edge-level flow classification · E-GraphSAGE + XGBoost · CIC-IDS2017 test set")
    st.markdown(REPLAY, unsafe_allow_html=True)

    tot = int(TL[[f"true_{c}" for c in ["Benign"] + ATTACKS]].sum().sum())
    att_t = int(TL[[f"true_{c}" for c in ATTACKS]].sum().sum())
    att_p = int(TL[[f"pred_{c}" for c in ATTACKS]].sum().sum())
    st.markdown('<div class="kpis">' +
                kpi("اتصالات مُحللة", f"{tot:,}") +
                kpi("هجمات حقيقية", f"{att_t:,}", "red") +
                kpi("إنذارات النموذج", f"{att_p:,}", "amber") +
                kpi("Macro-F1 (نظيف)", fmt(h.get("macro_clean_mean")), "green") +
                kpi("كشف وجود الهجوم F1", fmt(h.get("detect_clean_mean")), "green") +
                '</div>', unsafe_allow_html=True)

    days = list(dict.fromkeys(TL["day"]))
    day = st.selectbox("اليوم", days, index=len(days) - 1)
    t = TL[TL["day"] == day]
    fig = go.Figure()
    for c in ATTACKS:
        if t[f"pred_{c}"].sum() > 0:
            fig.add_trace(go.Scatter(x=t["minute"], y=t[f"pred_{c}"], name=f"{AR[c]} (النموذج)", stackgroup="p",
                                     mode="lines", line=dict(width=0.5, color=COL[c])))
    fig.add_trace(go.Scatter(x=t["minute"], y=t[[f"true_{c}" for c in ATTACKS]].sum(axis=1), name="الهجمات الحقيقية",
                             mode="lines", line=dict(color="#e8f6ff", width=1.5, dash="dot")))
    fig.update_layout(title="الهجمات لكل دقيقة: ما كشفه النموذج مقابل الحقيقة", yaxis_title="اتصالات / دقيقة")
    st.plotly_chart(dark(fig, 430), use_container_width=True)

    c1, c2 = st.columns(2)
    by_t = pd.Series({AR[c]: int(TL[f"true_{c}"].sum()) for c in ATTACKS})
    by_p = pd.Series({AR[c]: int(TL[f"pred_{c}"].sum()) for c in ATTACKS})
    f2 = go.Figure()
    f2.add_bar(y=by_t.index, x=by_t.values, orientation="h", name="حقيقي", marker_color="#3b5873")
    f2.add_bar(y=by_p.index, x=by_p.values, orientation="h", name="النموذج",
               marker_color=[COL[c] for c in ATTACKS])
    f2.update_layout(title="عدد الاتصالات لكل نوع هجوم (الأسبوع كله)", barmode="group", xaxis_type="log")
    c1.plotly_chart(dark(f2, 360), use_container_width=True)

    rows = [(MODEL_AR.get(k, k), SUM[k].get("macro_clean_mean")) for k in
            ["MLP", "XGBoost", "E-GraphSAGE", "Hybrid"] if k in SUM]
    f3 = go.Figure(go.Bar(x=[r[1] for r in rows], y=[r[0] for r in rows], orientation="h",
                          marker_color=["#3b5873", "#22b8ff", "#b16cff", "#00ff9c"][:len(rows)],
                          text=[fmt(r[1]) for r in rows], textposition="outside"))
    f3.update_layout(title="تحديد نوع الهجوم: Macro-F1 بعد التنظيف (متوسط 3 بذور)", xaxis_range=[0.8, 1.0])
    c2.plotly_chart(dark(f3, 360), use_container_width=True)

# ================================================================== 2. خريطة الشبكة
elif PAGE.startswith("🕸️"):
    header("خريطة الشبكة", "Nodes = IP hosts · Edges = flows (aggregated per pair) · colored by model prediction")
    st.markdown(REPLAY, unsafe_allow_html=True)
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
    pick = st.selectbox("النافذة الزمنية", keys, index=first_bot, format_func=labels.get)
    color_by = st.radio("لوّن الخطوط حسب", ["قرار النموذج", "التسمية الحقيقية"], horizontal=True)
    key = "pred" if color_by == "قرار النموذج" else "true"

    e = ED[ED["window"] == pick].copy()
    G = nx.Graph()
    for r in e.itertuples():
        G.add_edge(r.src, r.dst, weight=float(np.log1p(r.n)))
    pos = nx.spring_layout(G, seed=7, k=1.2 / np.sqrt(max(G.number_of_nodes(), 1)), iterations=60)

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
                                     line=dict(color=COL[c], width=1), opacity=.35))
        else:   # خطوط الهجوم: سُمكها حسب عدد الاتصالات
            for i, r in enumerate(sub.itertuples()):
                (x0, y0), (x1, y1) = pos[r.src], pos[r.dst]
                fig.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines", name=AR[c],
                                         showlegend=(i == 0), legendgroup=c, hoverinfo="skip",
                                         line=dict(color=COL[c], width=2 + 2.2 * np.log10(1 + r.n)),
                                         opacity=.9))
        mx = [(pos[r.src][0] + pos[r.dst][0]) / 2 for r in sub.itertuples()]
        my = [(pos[r.src][1] + pos[r.dst][1]) / 2 for r in sub.itertuples()]
        tip = [f"{r.src} → {r.dst}<br>اتصالات: {r.n:,}<br>النموذج: {AR[r.pred]} ({r.conf:.0%})<br>الحقيقة: {AR[r.true]}"
               for r in sub.itertuples()]
        fig.add_trace(go.Scatter(x=mx, y=my, mode="markers", marker=dict(size=6, color=COL[c], opacity=0),
                                 hovertext=tip, hoverinfo="text", showlegend=False))
    deg = dict(G.degree())
    nodes = list(G.nodes())
    hot = set(e.loc[e["att_pred"] + e["att_true"] > 0, "src"]) | set(e.loc[e["att_pred"] + e["att_true"] > 0, "dst"])
    fig.add_trace(go.Scatter(
        x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers+text",
        text=[n if (deg[n] >= 6 or n in hot) else "" for n in nodes], textposition="top center",
        textfont=dict(family="JetBrains Mono", size=10, color="#cfe3f5"),
        marker=dict(size=[8 + 2.2 * np.sqrt(deg[n]) for n in nodes],
                    color=["#ff3b5c" if n in hot else "#2b4a66" for n in nodes],
                    line=dict(color="#e8f6ff", width=.6)),
        hovertext=[f"{n}<br>اتصال بـ {deg[n]} جهاز" for n in nodes], hoverinfo="text", showlegend=False))
    fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
    fig.update_layout(title=f"{pick:%A %d/%m  %H:%M} — {G.number_of_nodes()} جهاز، {len(e)} زوج اتصال")
    st.plotly_chart(dark(fig, 620), use_container_width=True)
    if ((e["src"] == "172.16.0.1") & (e["dst"] == "192.168.10.50") & (e["att_true"] > 0)).any():
        st.markdown('<div class="note">🎯 لاحظ الخط السميك بين الجدار الناري <span class="mono">172.16.0.1</span> '
                    'وخادم الويب <span class="mono">192.168.10.50</span>: كل هجمات DoS وفحص المنافذ والتخمين وهجمات الويب '
                    'تمر من هذا الزوج وحده. هذا هو "الطريق المختصر" في البيانات، ولذلك أخفينا العناوين عن النموذج.</div>',
                    unsafe_allow_html=True)
    elif (e["dst"] == "205.174.165.73").any() and (e["att_true"] > 0).any():
        st.markdown('<div class="note">🤖 أجهزة داخلية متعددة تتصل بنفس الجهاز الخارجي <span class="mono">205.174.165.73</span> '
                    '(جهاز تحكم Botnet). هذا النمط لا يظهر في اتصال واحد، بل في شكل الرسم البياني كله، '
                    'ولذلك يتفوق النموذج البياني هنا.</div>', unsafe_allow_html=True)

    a = e[(e["att_true"] > 0) | (e["att_pred"] > 0)].sort_values("n", ascending=False)
    c1, c2, c3 = st.columns(3)
    c1.metric("اتصالات هجومية (حقيقة)", f"{int(e['att_true'].sum()):,}")
    c2.metric("اتصالات هجومية (النموذج)", f"{int(e['att_pred'].sum()):,}")
    c3.metric("أزواج أجهزة متورطة", f"{len(a):,}")
    if len(a):
        show = a[["src", "dst", "n", "att_true", "att_pred", "pred", "true", "conf"]].head(40).copy()
        show.columns = ["المصدر", "الوجهة", "اتصالات", "هجوم (حقيقة)", "هجوم (النموذج)", "قرار النموذج", "الحقيقة", "الثقة"]
        st.dataframe(show, use_container_width=True, hide_index=True)

# ================================================================== 3. سجل التنبيهات
elif PAGE.startswith("🚨"):
    header("سجل التنبيهات", "Alert feed · hybrid model · replay of recorded test traffic")
    st.markdown(REPLAY, unsafe_allow_html=True)
    cls = st.multiselect("أنواع الهجوم", ATTACKS, default=ATTACKS, format_func=lambda c: AR[c])
    th = st.slider("أقل ثقة لإظهار التنبيه", 0.3, 0.99, 0.6, 0.01)
    a = AL[AL["pred"].isin(cls) & (AL["conf"] >= th)].sort_values("time")
    ok = (a["pred"] == a["true"]).mean() if len(a) else np.nan
    st.markdown('<div class="kpis">' + kpi("تنبيهات", f"{len(a):,}", "amber") +
                kpi("صحيحة (نفس النوع الحقيقي)", f"{ok:.0%}" if len(a) else "—", "green") +
                kpi("إنذارات كاذبة (الحقيقة طبيعي)", f"{(a['true'] == 'Benign').sum():,}", "red") + "</div>",
                unsafe_allow_html=True)

    n = st.slider("عدد التنبيهات في المحاكاة", 10, 200, 40)
    speed = st.slider("السرعة (ثانية بين تنبيه وآخر)", 0.02, 0.5, 0.08)
    if st.button("▶️ تشغيل المحاكاة") and len(a):
        sample = a.sample(min(n, len(a)), random_state=int(time.time()) % 1000).sort_values("time")
        box, bar = st.empty(), st.progress(0)
        log = []
        for i, r in enumerate(sample.itertuples()):
            mark = "✅" if r.pred == r.true else ("⚠️ FP" if r.true == "Benign" else "❔")
            log.insert(0, f'<span style="color:{COL[r.pred]}">■ {r.pred:<10}</span> {r.time:%a %H:%M}  '
                          f'{r.src:>15} → {r.dst:<15}:{r.dport:<5}  conf {r.conf:.0%}  {mark}')
            box.markdown('<div class="feed">' + "<br>".join(log[:16]) + "</div>", unsafe_allow_html=True)
            bar.progress((i + 1) / len(sample))
            time.sleep(speed)
    show = a.tail(300).iloc[::-1].copy()
    show["pred"] = show["pred"].map(AR); show["true"] = show["true"].map(AR)
    show.columns = ["الوقت", "المصدر", "الوجهة", "المنفذ", "قرار النموذج", "الحقيقة", "الثقة"]
    st.dataframe(show, use_container_width=True, hide_index=True)

# ================================================================== 4. النتائج
elif PAGE.startswith("⚖️"):
    header("النتائج والمقارنة", "Temporal split · 3 seeds · test set opened once")
    st.markdown("كل الأرقام على **مجموعة الاختبار** (آخر 28% من كل هجوم زمنياً)، متوسط ثلاث بذور. "
                "**النظيف** = بعد استبعاد اتصالات Botnet التي وقعت بعد انتهاء الهجوم الرسمي.")
    order = ["Rule (IP pair)", "Lookup (src,dst,port)", "MLP", "XGBoost", "E-GraphSAGE", "Hybrid"]
    rows = []
    for k in order:
        if k in SUM:
            s = SUM[k]
            rows.append([MODEL_AR[k], fmt(s.get("macro_full_mean")), fmt(s.get("macro_clean_mean")),
                         fmt(s.get("detect_clean_mean"), 4), fmt(s.get("dos_R_mean"), 2), fmt(s.get("bot_F1_mean"), 2)])
    st.dataframe(pd.DataFrame(rows, columns=["النموذج", "نوع الهجوم (أصلي)", "نوع الهجوم (نظيف)",
                                             "كشف وجود الهجوم", "كشف DoS", "Botnet F1"]),
                 use_container_width=True, hide_index=True)

    r, x, gnn = SUM.get("Rule (IP pair)", {}), SUM.get("XGBoost", {}), SUM.get("E-GraphSAGE", {})
    c1, c2, c3 = st.columns(3)
    c1.markdown(f'<div class="card"><h4>🎯 الطريق المختصر</h4><div class="big" style="color:#ffb020">'
                f'{fmt(r.get("detect_clean_mean"), 4)}</div><p>قاعدة من سطر واحد تحفظ عنوانين تكشف وجود الهجوم '
                f'أفضل من كل النماذج. لذلك المعيار الحقيقي هو تحديد <b>نوع</b> الهجوم.</p></div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="card"><h4>🕸️ فائدة الرسم البياني</h4><div class="big" style="color:#ff6ad5">'
                f'{fmt(x.get("bot_F1_mean"), 2)} → {fmt(h.get("bot_F1_mean"), 2)}</div><p>Botnet F1 من XGBoost إلى الهجين: '
                f'الرسم البياني يرى أجهزة متعددة تتصل بنفس جهاز التحكم، فيقلّ الإنذار الكاذب.</p></div>', unsafe_allow_html=True)
    c3.markdown(f'<div class="card"><h4>⚠️ الخطأ الجماعي</h4><div class="big" style="color:#ff3b5c">'
                f'{fmt(x.get("dos_R_mean"), 2)} → {fmt(gnn.get("dos_R_mean"), 2)}</div><p>كشف DoS من XGBoost إلى GNN: '
                f'النموذج البياني يخطئ في دقائق كاملة معاً عند نهايات الهجمات، لأن الاتصالات تشترك في السياق.</p></div>',
                unsafe_allow_html=True)

    st.markdown("### مصفوفات الالتباس (البذرة 0، تقييم نظيف)")
    classes = M["classes"]
    cols = st.columns(len(M["confusion"]))
    for col, (name, cm) in zip(cols, M["confusion"].items()):
        cm = np.array(cm); norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        f = go.Figure(go.Heatmap(z=norm, x=classes, y=classes, colorscale=[[0, "#0b1320"], [1, "#00ff9c"]],
                                 showscale=False, text=cm, texttemplate="%{text:,}",
                                 hovertemplate="حقيقي %{y}<br>متوقع %{x}<br>%{text:,}<extra></extra>"))
        rep = M["reports"].get(name, {})
        f.update_layout(title=f"{MODEL_AR.get(name, name)} · Acc {rep.get('accuracy_clean', float('nan')):.4f}",
                        xaxis_title="المتوقع", yaxis_title="الحقيقي", yaxis_autorange="reversed")
        col.plotly_chart(dark(f, 430), use_container_width=True)

    st.markdown("### Precision / Recall / F1 لكل فئة (البذرة 0، تقييم نظيف)")
    pick = st.radio("النموذج", list(M["reports"]), horizontal=True, format_func=lambda k: MODEL_AR.get(k, k))
    rep = M["reports"][pick]
    st.dataframe(pd.DataFrame([[c, rep[c]["precision"], rep[c]["recall"], rep[c]["f1-score"], int(rep[c]["support"])]
                               for c in classes], columns=["الفئة", "Precision", "Recall", "F1", "العدد"]).round(4),
                 use_container_width=True, hide_index=True)
    st.caption("Accuracy قريبة من 99.9% لكل النماذج لأن أغلب الحركة طبيعية، لذلك هي مضلِّلة هنا والمقياس الأساسي Macro-F1.")

# ================================================================== 5. فحص ملف
elif PAGE.startswith("📂"):
    header("فحص ملف اتصالات", "Tabular XGBoost model (phase 1) · CICIDS2017 MachineLearningCVE columns")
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
        elif os.path.exists("demo_balanced.csv") and st.button("جرّب عيّنة تجريبية"):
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
                st.markdown('<div class="kpis">' + kpi("سجلات", f"{len(src):,}") +
                            kpi("مشبوهة", f"{int((src['Prediction'] != 'Benign').sum()):,}", "red") + "</div>",
                            unsafe_allow_html=True)
                f = go.Figure(go.Bar(x=vc.index, y=vc.values, marker_color=[COL.get(c, "#22b8ff") for c in vc.index]))
                f.update_layout(title="توزيع التنبؤات", yaxis_type="log")
                st.plotly_chart(dark(f, 360), use_container_width=True)
                st.dataframe(src[src["Prediction"] != "Benign"][["Prediction", "Confidence"] +
                             [c for c in ["Destination Port", "Flow Duration"] if c in src]].head(300),
                             use_container_width=True)

# ================================================================== 6. عن المشروع
else:
    header("عن المشروع", "Graph Neural Network-Based NIDS · Edge-Level Flow Classification · CIC-IDS2017")
    st.markdown("""
**الفكرة:** نمثّل الشبكة رسماً بيانياً: **الأجهزة عُقد** و**الاتصالات حواف**، ويصنّف نموذج **E-GraphSAGE** كل اتصال
إلى طبيعي أو أحد خمسة أنواع هجوم، مستفيداً من شكل الاتصالات حول كل جهاز.

**المنهجية باختصار:**
1. نسخة CIC-IDS2017 التي تحتفظ بالعناوين والوقت (2,830,743 اتصالاً)، مع تصحيح الوقت والتحقق منه مقابل الجدول الرسمي.
2. تقسيم **زمني** داخل كل نوع هجوم: 60% تدريب، 10% تحقق، 28% اختبار، وفاصل 2%.
3. رسم بياني لكل نافذة 5 دقائق، و**عناوين IP مخفية عن النموذج** حتى لا يحفظها.
4. مقارنة مع XGBoost وMLP وقاعدة العنوانين وجدول الحفظ، على ثلاث بذور، والاختبار يُفتح مرة واحدة.

**أهم النتائج:** الهجين يبلغ Macro-F1 ≈ 0.98 في تحديد نوع الهجوم؛ الرسم البياني يفيد في Botnet ويضر في نهايات DoS؛
و89% من اتصالات Botnet في الاختبار وقعت بعد انتهاء الهجوم رسمياً (مشكلة تسمية في البيانات).

**القيود:** مجموعة بيانات واحدة من 2017، والعرض هنا إعادة تشغيل لبيانات مسجلة وليس التقاطاً حياً.

إشراف: زيد نضال خضير
""")
    tv = pd.DataFrame(M.get("time_validation", []))
    if len(tv):
        tv.columns = ["الهجوم", "العدد", "أول وقت", "آخر وقت", "الوقت الرسمي", "% داخل الوقت الرسمي"]
        st.markdown("**التحقق من تصحيح الوقت مقابل الجدول الرسمي:**")
        st.dataframe(tv, use_container_width=True, hide_index=True)
