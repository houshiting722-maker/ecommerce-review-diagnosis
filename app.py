"""电商评论诊断、整改与算法评估工作台。"""
import json
import hashlib
from io import BytesIO
from diagnosis import (DIMS, SHORT, PLANS, OTHER, HIGH, GRAY, GOOD, VOID, batch_predict_sentiment,
                       sample_rows, summarize, detail_csv, build_markdown_report, enhance,
                       predict, consensus, local_hits, finalize, highlight)
from html import escape

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from sentiment import OUT, clean, tokenize

st.set_page_config(page_title="电商评论诊断与商品优化平台", page_icon="💬", layout="wide")
st.markdown("""
<style>
.stApp {
    --blue: #315ade;
    --ink: #152743;
    --muted: #566881;
    --line: #dce4ef;
    --green: #10B981;
    --red: #EF4444;
    background: #f3f6fb;
    color: var(--ink);
    font-family: Inter, "Microsoft YaHei", sans-serif;
}
.stApp [data-testid="stToolbar"], .stDeployButton, .stAppDeployButton, footer,
[data-testid="stHeader"] {display:none}
.stMainBlockContainer {max-width: 1220px; padding: 2rem 3rem 4rem}
.hero, .hero-stats, .row, .pills, .legend {
    display:flex; align-items:center; gap:10px; flex-wrap:wrap;
}
.hero, .row, .legend {justify-content:space-between}
.hero {
    background:radial-gradient(ellipse at 85% 100%, #3868d9, transparent 65%),
               linear-gradient(115deg,#12284b,#20489b);
    color:white; border-radius:16px; padding:28px 32px; gap:20px;
}
.hero h1 {color:white; padding:0; font-size:clamp(23px,3vw,30px); font-weight:750}
.hero .subtitle {color:#dce9ff; margin-top:8px; font-size:14px}
.hero-stats div {
    background:#ffffff15; border:1px solid #ffffff40; border-radius:12px;
    padding:10px 16px; color:#e3edff; font-size:13px;
}
.hero-stats b {display:block; color:white; font-size:22px; font-variant-numeric:tabular-nums}
.stTabs [role="tablist"] {gap:28px; margin-bottom:8px}
.stTabs [role="tab"] {color:var(--muted); height:46px}
.stTabs [role="tab"] p {font-weight:650; font-size:16px}
.stTabs [role="tab"][aria-selected="true"] {color:var(--blue)}
.stTabs [data-baseweb="tab-highlight"] {background:var(--blue); height:3px}
.panel, .st-key-editor, .st-key-features, .st-key-merchant_charts, .st-key-charts, .st-key-detail,
[class*="st-key-case_"] {
    background:white; border:1px solid var(--line); border-radius:12px;
    padding:20px 24px; box-shadow:0 3px 10px #1b365807; transition:box-shadow .2s;
}
.panel:hover, .st-key-editor:hover, .st-key-features:hover {
    box-shadow:0 7px 22px #1b365814;
}
.st-key-editor, .st-key-features {gap:12px}
.heading {font-weight:700; font-size:18px; line-height:32px; color:var(--ink)}
.st-key-examples button {
    background:#f1f5ff; color:#284eb7; border:1px solid #dde6ff;
    min-height:30px; border-radius:99px; padding:3px 15px;
}
.st-key-examples button p {font-size:13px}
.st-key-examples button:hover {background:#dfeaff; border-color:#789bf8}
.st-key-editor textarea {background:#f8faff; color:var(--ink); font-size:16px; padding:14px}
.st-key-editor [data-baseweb="textarea"] {border-radius:10px; border-color:#cad7ed}
.st-key-editor [data-baseweb="textarea"]:focus-within {border-color:var(--blue)}
.st-key-editor button[kind="primary"] {
    background:var(--blue); color:white; border:none; padding:8px 25px;
    border-radius:9px; box-shadow:0 3px 9px #315ade30;
}
.st-key-editor button[kind="primary"]:hover {background:#2047c7}
.pos {--accent:var(--green); --wash:#dcf9ed; --deep:#046445}
.neg {--accent:var(--red); --wash:#ffebeb; --deep:#ae232b}
.panel {border-color:var(--accent,var(--line)); border-top-width:3px}
.tag, .token {
    display:inline-flex; align-items:center; gap:7px; color:var(--deep,#405574);
    background:var(--wash,#eef3fa); padding:5px 12px; border-radius:99px;
    font-size:14px; font-weight:600; overflow-wrap:anywhere; max-width:100%;
}
.tag::before {content:""; width:8px; height:8px; background:var(--accent); border-radius:50%}
.score {font-size:36px; font-weight:750; letter-spacing:-1px; margin:10px 0; color:var(--deep)}
.score small, .hint {font-size:13px; font-weight:400; color:var(--muted); letter-spacing:0}
.track {height:11px; background:var(--red); border-radius:10px; overflow:hidden}
.track div {height:100%; background:var(--green)}
.legend {margin-top:9px; font-size:14px; font-weight:600; font-variant-numeric:tabular-nums}
.legend span {color:var(--deep)}
.pills {gap:7px; margin:8px 0 12px}
.pills .tag::before {display:none}
.pills .tag small {font-variant-numeric:tabular-nums; font-weight:500}
.tokens {max-height:130px; overflow:auto}
.st-key-features [role="radiogroup"] {gap:14px}
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] p {
    color:#364d69; opacity:1;
}
.stApp [data-testid="stWidgetLabel"] p, .stApp [role="radiogroup"] label p,
.stApp [data-testid="stText"], .stApp [data-testid="stHeading"] h3,
.stApp [data-testid="stExpander"] summary {
    color:var(--ink);
}
.stApp details {background:white; border:1px solid var(--line)}
.stApp [data-baseweb="radio"] > div:first-child {background:#c5d1e5}
.stApp [data-baseweb="radio"]:has(input:checked) > div:first-child {background:var(--blue)}
.stApp [data-baseweb="radio"] > div:first-child > div {background:white}
.stApp details summary, .stApp details[open] summary, .stApp details summary:hover {
    background:#edf3ff !important; color:var(--ink) !important;
}
.stApp details summary :is(p,span,svg) {color:#28488c !important}
.case-text {color:var(--ink); overflow-wrap:anywhere; white-space:pre-wrap; line-height:1.7}
.st-key-detail {padding-bottom:24px}
.stApp [data-testid="stRadio"] {margin-top:8px}
.stApp [data-testid="stAlertContainer"] {background:#fff5dc; color:#864500}
.stApp [data-testid="stAlertContainer"] p {color:#864500}
.st-key-error-metrics [data-testid="stMetric"] {
    background:white; border-color:var(--line); border-radius:12px; min-height:116px;
}
.st-key-error-metrics [data-testid="stMetricLabel"] p {
    color:var(--muted); font-size:15px; font-weight:600;
}
.st-key-error-metrics [data-testid="stMetricValue"] {
    color:var(--ink); font-size:32px; font-weight:750; font-variant-numeric:tabular-nums;
}
.st-key-error-metrics [data-testid="stMetricDelta"] {
    background:#e8efff; color:#23458a; font-size:13px; font-weight:650;
}
.st-key-error-metrics [data-testid^="stMetricDeltaIcon-"] {display:none}
.panel {margin-bottom:16px}
.st-key-editor textarea {caret-color:var(--blue)}
.grid-wrap {overflow:auto; border:1px solid var(--line); border-radius:12px; background:white}
.grid-wrap table {width:100%; margin:0; color:var(--ink); font-variant-numeric:tabular-nums}
.grid-wrap table :is(td,th) {
    border:0; padding:11px 16px; text-align:right; white-space:nowrap;
    background:white; color:var(--ink); font-size:14px;
}
.grid-wrap table tr+tr td {border-top:1px solid #edf1f7}
.grid-wrap table th {background:#e6eefb; color:#304f82}
.grid-wrap table :is(td,th):first-child {text-align:left; font-weight:600}
.matrix tr:first-child td:nth-child(2), .matrix tr:last-child td:last-child {
    background:#ddf7ed; color:#06644b; font-weight:700;
}
.matrix tr:first-child td:last-child, .matrix tr:last-child td:nth-child(2) {
    background:#fff0ef; color:#ac2e37;
}
.methods {display:grid; grid-template-columns:repeat(3,1fr); gap:16px; margin:10px 0 4px}
.method-card {background:white; border:1px solid var(--line); border-top:3px solid var(--blue);
    border-radius:12px; padding:18px 22px; box-shadow:0 3px 10px #1b365807}
.method-card h4 {font-size:16px; font-weight:700; color:var(--ink); margin:0 0 2px}
.method-card .sub {font-size:12px; color:var(--muted); margin-bottom:10px}
.method-card p {font-size:13px; line-height:1.65; color:#364d69; margin:6px 0}
.method-card b {color:var(--ink)}
.method-note {background:#eef3ff; border:1px solid #d6e2fb; border-radius:12px;
    padding:14px 20px; font-size:13px; line-height:1.7; color:#2c466e; margin-top:14px}
.method-note b {color:#1b3a72}
@media(max-width:760px) {
    .methods {grid-template-columns:1fr}
    .stMainBlockContainer {padding:14px 12px 40px}
    .hero, .panel, .st-key-editor, .st-key-features {padding:16px}
    .hero-stats div {padding:7px 12px}
    .hero-stats b {font-size:18px}
    .stTabs [role="tablist"] {gap:16px}
    .st-key-examples button {padding:3px 10px}
    .grid-wrap table :is(td,th) {padding:9px 7px; font-size:13px}
    .st-key-detail, .st-key-merchant_charts, .st-key-charts {padding:12px}
    .st-key-examples {gap:6px}
    .st-key-merchant_charts, .st-key-charts, .matrix {margin-top:12px}
    .st-key-detail .grid-wrap {margin-bottom:12px}
}
.hero {padding:24px; display:grid; grid-template-columns:1.15fr 1fr}
.hero-stats {display:grid; grid-template-columns:1fr 1.4fr 1.1fr;gap:7px}
.hero-stats div {padding:12px 10px;min-height:82px}
.hero-stats b {font-size:clamp(15px,1.25vw,19px);margin-top:5px}
.kpis {display:grid;grid-template-columns:repeat(4,1fr);gap:14px}
.kpis .panel {border-top:1px solid var(--line);padding:16px 20px;margin-bottom:0}
.kpis strong {display:block;font-size:29px;line-height:1.6;color:#19346a}
.kpis .panel:nth-child(2) strong {color:#ba3644}
.task {padding:14px 18px;margin-bottom:0;border-top-width:1px;line-height:1.65;overflow-wrap:anywhere}
.task .hint {margin:4px 0}
.level {font-weight:650;background:#eaf0ff;color:#254abe;padding:3px 8px;border-radius:6px;font-size:13px}
.P0, .case-text mark, .stApp mark {background:#ffe6e7;color:#a42734}
.P1 {color:#924a06;background:#fff0d8}
.change {background:#f1f4f8;color:#50617a;padding:12px;border-radius:8px;margin-top:8px}
.better {background:#e2f8ef;color:#075f48}
.stApp [data-testid="stSelectbox"] [data-baseweb="select"]>div,.stApp [data-baseweb="input"] input {background:white;color:#152743}
.stApp [data-testid="stTabs"] [role="tablist"] {overflow-x:auto}
@media(max-width:1050px){.hero {grid-template-columns:1fr}.hero-stats{max-width:540px}}
@media(max-width:760px){.kpis {grid-template-columns:repeat(2,1fr);gap:8px}.kpis .panel {padding:12px}.hero-stats div{padding:8px 6px;font-size:11px}.hero-stats b{font-size:14px}.stTabs [role="tab"] p{font-size:14px}.st-key-merchant_charts, .st-key-charts{padding:12px}}

/* Keep native widgets legible on the light panels even in a dark browser theme. */
.stApp :is(input,textarea)::placeholder {
    color:#526581 !important; -webkit-text-fill-color:#526581; opacity:1 !important;
}
.stApp [data-testid="stText"], .stApp [data-testid="stText"] *,
.stApp [data-testid="stSelectbox"] [data-baseweb="select"] svg {
    color:#203858 !important;
}
.stApp :is(.stFormSubmitButton,.stDownloadButton,.stButton) button:is([kind="primary"],[kind="primaryFormSubmit"]),
.stApp [data-testid="stFormSubmitButton"] button {
    background:#2851cd !important; border-color:#2851cd !important; color:white !important;
}
.stApp :is(.stFormSubmitButton,.stDownloadButton,.stButton) button:is([kind="primary"],[kind="primaryFormSubmit"]):hover,
.stApp [data-testid="stFormSubmitButton"] button:hover {
    background:#1d3fa6 !important;
}
.stApp .stDownloadButton button[kind="secondary"] {
    background:white; color:#23458a; border-color:#849ac0;
}
.stApp :is(.stFormSubmitButton,.stDownloadButton,.stButton,[data-testid="stFormSubmitButton"]) button :is(p,span) {
    color:inherit !important;
}
/* Dimension pills have their own Streamlit button kinds. */
.st-key-issue_filters button {
    background:#fff !important;
    color:#203858 !important;
    border:1px solid #879dbc !important;
}
.st-key-issue_filters button:hover {
    background:#e5eeff !important;
    color:#173d98 !important;
    border-color:#2851cd !important;
}
.st-key-issue_filters button:is([kind="pillsActive"],[data-testid="stBaseButton-pillsActive"],[aria-pressed="true"]) {
    background:#2851cd !important;
    color:#fff !important;
    border-color:#2851cd !important;
}
.st-key-issue_filters button * {color:inherit !important}
.st-key-issue_filters button:focus-visible {outline:2px solid #173d98; outline-offset:2px}
</style>
""", unsafe_allow_html=True)
names = {"NB": "朴素贝叶斯", "LR": "逻辑回归", "SVM": "线性支持向量机"}
labels = ["负面", "正面"]
path = OUT / "models.joblib"
if not path.exists():
    st.info("请先在项目目录运行 python train.py 完成训练。")
    st.stop()


@st.cache_resource(show_spinner=False)
def load_models(modified):
    """按模型文件修改时间戳缓存加载向量化器与分类器对，重训后自动刷新缓存。"""
    return joblib.load(path)


models = load_models(path.stat().st_mtime_ns)
report = json.loads((OUT / "metrics.json").read_text(encoding="utf8"))
prediction_path = OUT / "predictions.csv"
if not prediction_path.exists():
    prediction_path = OUT / "predictions_demo.csv"


def render_result(name, probs):
    """渲染单个分类器的情感预测卡片；当输入未命中词表（零向量）时提示补充细节。"""
    if probs is None:
        st.markdown(f'<div class="panel"><div class="heading">{names[name]}</div>'
                    '未匹配到训练词表，请补充评论细节。</div>', unsafe_allow_html=True)
        return
    index = probs.argmax()
    style = "pos" if index else "neg"
    st.markdown(f"""
<div class="panel {style}">
  <div class="row"><span class="heading">{names[name]}</span>
    <span class="tag">{labels[index]}</span></div>
  <div class="score">{probs[index]:.1%} <small>预测置信度</small></div>
  <div class="track" aria-hidden="true"><div style="width:{probs[1]:.5%}"></div></div>
  <div class="legend"><span class="pos">正面 {probs[1]:.1%}</span>
    <span class="neg">负面 {probs[0]:.1%}</span></div>
</div>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def feature_names(name, modified):
    """缓存指定模型配套 TF-IDF 词表中的特征名称数组。"""
    return models[name][0].get_feature_names_out()


def top_features(name, x):
    """计算当前输入命中特征对“正面相对负面”的对数几率贡献，返回正向与负向 Top 5 词项。"""
    model = models[name][1]
    terms = feature_names(name, path.stat().st_mtime_ns)
    # 统一采用对数几率口径：NB 取正负对数条件概率差，LR/SVM 取线性模型系数
    if name == "NB":
        logs = model.feature_log_prob_
        weights = logs[1, x.indices] - logs[0, x.indices]
    elif name == "SVM":
        # 线性 SVM 经 CalibratedClassifierCV 包装，系数在内部 estimator 上
        weights = model.calibrated_classifiers_[0].estimator.coef_[0, x.indices]
    else:
        weights = model.coef_[0, x.indices]
    scores = sorted(zip(x.data * weights, terms[x.indices]), reverse=True)
    positive = [(word, score) for score, word in scores if score > 0][:5]
    negative = [(word, score) for score, word in reversed(scores) if score < 0][:5]
    return positive, negative


def show_features(tokens, vectors):
    """展示分词结果，并按用户选定模型输出正/负向 Top 5 关键特征词及其对数几率贡献。"""
    with st.container(key="features"):
        st.markdown('<div class="heading">分词与关键特征词</div>', unsafe_allow_html=True)
        pills = "".join(f'<span class="token">{escape(t)}</span>' for t in tokens.split())
        st.markdown(f'<div class="hint">有效分词 · {len(tokens.split())} 个</div>'
                    f'<div class="pills tokens">{pills}</div>', unsafe_allow_html=True)
        if not any(x.nnz for x in vectors.values()):
            return
        name = st.radio("贡献度模型", list(names), format_func=names.get,
                        horizontal=True, label_visibility="collapsed", key="explain")
        positive, negative = top_features(name, vectors[name])
        for col, title, style, terms in zip(st.columns(2), ["正向贡献", "负向贡献"],
                                            ["pos", "neg"], [positive, negative]):
            tags = "".join(f'<span class="tag {style}">{escape(word)} '
                           f'<small>{score:+.3f}</small></span>' for word, score in terms)
            col.markdown(f'<b>{title} · Top 5</b><div class="pills">'
                         f'{tags or "未命中该方向的特征"}</div>', unsafe_allow_html=True)
        st.caption("贝叶斯与逻辑回归展示正负对数几率贡献，SVM 展示首个校准前分类器的决策分数贡献。"
                   "未计入类别先验或截距。")


def display_table(frame, style=""):
    """将 DataFrame 渲染为统一样式的 HTML 表格（浮点保留 4 位小数，大整数自动加千分位）。"""
    formatters = {
        col: (lambda v: f"{int(v):,}")
        for col in frame.columns
        if pd.api.types.is_integer_dtype(frame[col])
    }
    html = frame.to_html(index=False, border=0, justify="right",
                         float_format="{:.4f}".format, formatters=formatters)
    st.markdown(f'<div class="grid-wrap {style}">{html}</div>', unsafe_allow_html=True)


def show_chart(chart):
    chart = chart.configure(background="white").configure_view(stroke=None).configure_axis(
        gridColor="#e5ecf5", labelColor="#304766", titleColor="#304766",
        labelFontSize=12, domain=False, tickSize=0, labelPadding=6,
    ).configure_legend(labelColor="#304766", labelFontSize=13)
    st.altair_chart(chart, theme=None, use_container_width=True)



def html(markup):
    st.html(markup)


def read_upload(data, filename):
    if filename.lower().endswith(".xlsx"):
        try:
            import openpyxl
        except ImportError:
            raise ValueError("Excel 读取需要 openpyxl，请安装后重试，或另存为 CSV 上传。")
        return pd.read_excel(BytesIO(data), engine="openpyxl", dtype=str, keep_default_na=False)
    for codec in ("utf-8-sig", "gb18030"):
        try:
            return pd.read_csv(BytesIO(data), encoding=codec, dtype=str, keep_default_na=False, skip_blank_lines=False)
        except UnicodeDecodeError:
            continue
    raise ValueError("请将表格另存为 UTF-8 CSV 后上传。")


@st.cache_data(show_spinner=False)
def demo_data(stamp):
    df = pd.read_csv(prediction_path, keep_default_na=False)
    return sample_rows(df, models, report)


def activate(batch_id, source, rows, enhanced=0):
    stats = summarize(rows)
    st.session_state.active = dict(key=batch_id, source=source, rows=rows, stats=stats,
                                    markdown=build_markdown_report(rows, source), csv=detail_csv(rows),
                                    enhanced=enhanced)
    for key in ("dimension", "issue", "search", "risk", "offset"):
        st.session_state.pop(key, None)


def controls():
    state = st.session_state
    current = state.get("active", {})
    stamp = (path.stat().st_mtime_ns, (OUT / "metrics.json").stat().st_mtime_ns,
             prediction_path.name, prediction_path.stat().st_mtime_ns)
    mode = st.radio("评论来源", ["内置店铺样本模拟", "上传商家评论表"], horizontal=True, label_visibility="collapsed")
    if mode == "内置店铺样本模拟":
        cat = st.selectbox("商品品类", ["全部品类","衣服","平板","热水器","水果","洗发水","手机","计算机","书籍","蒙牛"])
        bid = (mode, cat, stamp)
        if current.get("key") != bid:
            with st.spinner("正在整理独立测试集中的风险评论…"):
                all_rows = demo_data(stamp)
                rows = [dict(r, id=i) for i,r in enumerate(
                    (r for r in all_rows if cat == "全部品类" or r["cat"] == cat), 1)]
                activate(bid, "内置样本 · "+cat, rows)
    else:
        file = st.file_uploader("拖入 CSV 或 XLSX 文件，首行作为列名", type=["csv", "xlsx"])
        if file is None:
            return None
        data = file.getvalue()
        fingerprint = hashlib.sha256(data).hexdigest()
        try:
            if state.get("file_hash") != fingerprint:
                state.table = read_upload(data, file.name)
                state.file_hash = fingerprint
            df = state.table
            if df.empty:
                raise ValueError("表格中没有评论记录。")
        except (ValueError, ImportError) as err:
            st.text(str(err))
            return None
        except Exception:
            st.warning("表格解析失败，请检查文件、分隔符和工作表内容。")
            return None
        choices = list(df.columns)
        idx = next((i for i,c in enumerate(choices) if str(c).strip().lower() in
                    ("评论正文","评论内容","评价内容","评论","评价","买家评价","review","content","text","comment")), 0)
        column = st.selectbox("选择评论正文列", choices, index=idx)
        bid = (fingerprint, column, stamp)
        st.caption(f"读取到 {len(df):,} 行，空白和零向量将单独标记。")
        if st.button("开始批量诊断", type="primary"):
            with st.spinner("正在批量筛查与定位问题…"):
                rows = batch_predict_sentiment(df[column].fillna("").astype(str).tolist(), models, report)
                activate(bid, f"{file.name} · {column}", rows)
        if state.get("active", {}).get("key") != bid:
            return None
    active = state.active
    with st.expander("可选 · 大模型增强", expanded=False):
        st.caption("仅点击提交时，会把当前批次的风险评论发往指定 HTTPS 服务。高危优先，每条最多 600 字。请先移除个人信息。")
        with st.form("enhance", clear_on_submit=True):
            base = st.text_input("Base URL", placeholder="https://api.openai.com/v1")
            secret = st.text_input("API Key", type="password")
            model = st.text_input("Model Name", placeholder="填写服务商提供的模型名")
            limit = st.number_input("最多提交条数", min_value=1, max_value=30, value=10)
            submit = st.form_submit_button("提交本批风险评论并增强", type="primary")
        if submit:
            with st.spinner("正在核对原文证据…"):
                updated, count = enhance(active["rows"], base, secret, model, limit)
            if count:
                activate(bid, active["source"], updated, count)
            else:
                st.caption("本次未获得可验证的补充建议，继续显示已有结果。")
    return state.active


def hero(active):
    s = active["stats"] if active else None
    count = f"{s['n']:,}" if s else "—"
    rate = f"{s['rate']:.1%} · {s['high']:,} 条" if s and s["n"]>s["invalid"] else "—"
    first = SHORT[DIMS.index(s["plans"][0]["dimension"])] if s and s["plans"] else "暂无"
    html(f"""<div class="hero"><div><h1>电商评论诊断与商品优化平台</h1>
<div class="subtitle">从海量差评中定位主图、标题、详情页版面与品控短板，自动输出可执行整改方案</div></div>
<div class="hero-stats"><div>本期分析评论数<b>{count}</b></div>
<div>综合差评率 · 高危<b>{rate}</b></div><div>头号待整改问题<b>{first}</b></div></div></div>""")


def bars(items, dimension=False):
    df = pd.DataFrame([{"问题":p["short"] if dimension else p["problem_title"],
                        "提及条数":p["count"], "风险池占比":p["share"],
                        "处理方式":p["difficulty"], "优先级":p["priority"] if p["count"] else "—",
                        "严重度":p["severity"], "标注":f"{p['count']:,}  ·  {p['share']:.1%}"} for p in items])
    base = alt.Chart(df).encode(y=alt.Y("问题:N", sort=None, title=None, axis=alt.Axis(labelLimit=160)),
            x=alt.X("提及条数:Q", title=None, scale=alt.Scale(domain=[0,max(1,df["提及条数"].max()*1.38)]),
                    axis=alt.Axis(tickMinStep=1, tickCount=4)),
            tooltip=["问题","提及条数",alt.Tooltip("风险池占比:Q",format=".1%"),"严重度","优先级","处理方式"])
    bar = base.mark_bar(cornerRadiusEnd=5, height=17).encode(color=alt.Color("处理方式:N",
            scale=alt.Scale(domain=["页面速改","跨岗协同"],range=["#315ade","#0e9784"]),
            legend=alt.Legend(orient="top", title=None) if dimension else None))
    label = base.mark_text(align="left", dx=5, color="#243b60",fontSize=11).encode(text="标注:N")
    show_chart((bar+label).properties(height=max(65, len(df)*38)))


def badge(p):
    level = p["priority"]
    title = {"P0":"紧急","P1":"重点","P2":"持续优化"}[level]
    return f'<span class="level {level}">{level} {title}</span>'


def dashboard(active):
    s = active["stats"]
    html(f'<div style="color:#203858;font-weight:600">{escape(active["source"])}</div>')
    if active["enhanced"]:
        st.caption(f'已核验 {active["enhanced"]} 条增强建议，可在问题拆解与报告中查看。')
    high_pct = f'{s["rate"]:.1%} 占有效评论' if s["n"]>s["invalid"] else "暂无有效评论"
    metrics = [("分析评论总数",f'{s["n"]:,}',f'无效或未命中 {s["invalid"]:,} 条'),
               ("高危差评",f'{s["high"]:,}',high_pct),("分歧灰区",f'{s["gray"]:,}',"建议人工复核"),
               ("页面速赢覆盖",f'{s["quick"]:.1%}' if s["total"] else "—","主图、标题、版面合并去重")]
    html('<div class="kpis">'+''.join(f'<div class="panel"><div class="hint">{a}</div><strong>{b}</strong><div class="hint">{c}</div></div>' for a,b,c in metrics)+'</div>')
    st.caption(f'综合差评率按高危条数除以有效评论数计算。归因池共 {s["total"]:,} 条，含高危与分歧。各维度按评论去重，同条可命中多个维度。')
    if s["total"]:
        left, right = st.columns([1.18,1],gap="medium")
        with left, st.container(key="merchant_charts"):
            st.markdown("**问题分布**")
            bars(s["dims"][:5], True)
            st.caption(f'其他综合体验 {s["dims"][-1]["count"]:,} 条，可查看负向关键词线索。')
        with right:
            st.markdown("**优先整改 · Top 3**")
            for p in s["plans"][:3]:
                html(f'<div class="panel task">{badge(p)}　<b>{p["problem_title"]}</b>'
                     f'<div class="hint">{p["owner_role"]} · {p["count"]:,} 条 · {p["share"]:.1%}</div>{p["action_steps"][0]}</div>')
        with st.expander("查看各维度严重度与优先级依据"):
            st.caption("严重度取该维度命中问题的最高等级（1–5）。优先分 = 严重度 × 8 + 风险池覆盖率 × 30 + 组内高危率 × 20 + 页面速改加 10 分。四舍五入后 P0 ≥ 70，P1 ≥ 45，其余为 P2。")
            display_table(pd.DataFrame([{"维度":d["short"],"提及":d["count"],"占比":f'{d["share"]:.1%}',
                "严重度":d["severity"],"难度":d["difficulty"],"优先级":d["priority"] if d["count"] else "—",
                "得分":d["score"]} for d in s["dims"]]))
    else:
        st.info("本批暂无高危或分歧评论，可下载明细核对每条预测。")
    with st.container(horizontal=True):
        st.download_button("下载差评诊断与整改报告", active["markdown"].encode("utf-8"), "差评诊断与整改报告.md","text/markdown",type="primary",on_click="ignore")
        st.download_button("下载归因明细 CSV",active["csv"],"评论归因明细.csv","text/csv",on_click="ignore")


def breakdown(active):
    s = active["stats"]
    options = [d["name"] for d in s["dims"]]
    counts = {d["name"]:d["count"] for d in s["dims"]}
    first = s["plans"][0]["dimension"] if s["plans"] else options[0]
    with st.container(key="issue_filters"):
        dim = st.pills("选择问题维度", options, default=first, key="dimension",
                       format_func=lambda d:f"{d} · {counts[d]:,}") or first
    plans = [p for p in s["plans"] if p["dimension"] == dim]
    if not plans:
        st.info("当前批次未发现此类问题。")
        return
    if st.session_state.get("issue") not in [p["problem_title"] for p in plans]:
        st.session_state.pop("issue", None)
    a,b = st.columns([1.15,1],gap="large")
    with a:
        st.subheader("整改方案单")
        bars(plans)
        titles = [p["problem_title"] for p in plans]
        title = st.selectbox("定位细分问题，同步查看对应原声", titles, key="issue")
        p = next(x for x in plans if x["problem_title"] == title)
        evidence = [r for r in s["risky"] if title in r["hits"]]
        before, after = p["before_after_example"].split(" → ",1)
        steps = "".join(f'<li>{step}</li>' for step in p["action_steps"])
        html(f"""<div class="panel">{badge(p)}　<b>{p['owner_role']}</b> · {p['difficulty']}
<div class="heading">{title}</div><div class="hint">严重度 {p['severity']}/5 · 优先分 {p['score']} · {p['count']} 条中高危 {p['high']} 条</div>
<ol>{steps}</ol><div class="change">改前　{before}</div><div class="change better">改后　{after}</div></div>""")
        for r in evidence:
            if title in r["ai"]:
                st.text(f'定制建议 · #{r["id"]}　{r["ai"][title]}')
    with b:
        st.subheader("评论原声")
        pick = st.radio("风险筛选", ["全部",HIGH,GRAY], horizontal=True, key="risk")
        term = st.text_input("搜索原文", key="search",placeholder="输入关键词").strip().casefold()
        pool = [r for r in evidence if (pick=="全部" or r["risk"]==pick) and term in r["review"].casefold()]
        st.caption(f"共 {len(pool):,} 条，展示前 15 条。浅红色标出当前问题的证据。")
        for r in pool[:15]:
            word = r["hits"][title][0]
            clue = escape("、".join(r["clues"]))
            content = highlight(r["review"], [word])
            html(f'<div class="panel task"><div class="hint">#{r["id"]} · {r["risk"]} · 主因 {escape(r["primary"])}</div>'
                 f'<div class="case-text">{content}</div><div class="hint">{clue}</div></div>')


EXAMPLES = {"图片色差示例":"穿上不舒服，颜色和质感跟图片差异很大，建议慎重购买！后悔了！",
            "版面隐性收费示例":"其他的都好，就是安装费花了150，详情页根本没写清楚，感觉被骗了。",
            "反讽物流示例":"物流真快，等了一星期才收到。", "褒贬混合示例":"好大，好漂亮，有时有点卡"}
REPLIES = ["请告诉我们收到的色号或规格，我们会对照实物和展示图核查差异。",
           "请告知您选择的型号，我们会核对商品标注、订单和实物信息。",
           "我们会核对下单时的页面说明和费用明细，逐项向您解释并跟进处理。",
           "请通过订单页说明异常情况，我们会安排质量核查，并协助您办理售后。",
           "我们会通过订单记录核实发货及售后进度，并告知您下一次反馈时间。",
           "方便告诉我们具体在哪个环节遇到了问题吗？我们会跟进核实。"]


def one_review():
    st.session_state.setdefault("review",next(iter(EXAMPLES.values())))
    with st.container(key="editor"):
        with st.container(key="examples", horizontal=True):
            for label, value in EXAMPLES.items():
                if st.button(label):
                    st.session_state.review = value
        text = st.text_area("评论内容", key="review", max_chars=3000,height=100)
        st.button("开始分析",type="primary")
    cache_key = (text, path.stat().st_mtime_ns, (OUT / "metrics.json").stat().st_mtime_ns)
    if st.session_state.get("single_key") != cache_key:
        st.session_state.single_result = predict([text], models, report)
        st.session_state.single_key = cache_key
    tokens, matrices, prob = st.session_state.single_result
    vectors = {k:x.getrow(0) for k,x in matrices.items()}
    results = {k:p[0] if vectors[k].nnz else None for k,p in prob.items()}
    votes = [int(p.argmax()) for p in results.values() if p is not None]
    risk = consensus(votes)
    if risk == VOID:
        st.warning("无效/未命中词表，请补充具体的商品使用体验。")
    else:
        hits = local_hits(text)
        if not hits and risk != GOOD:
            hits[OTHER] = ("","")
        row = {"hits":hits}
        finalize(row)
        dims = row["dims"]
        state = "存在分歧预警" if risk==GRAY else "判定一致" if len(votes)>1 else "单模型有效"
        if risk==GOOD and hits:
            state += " · 命中投诉信号，请复核反讽或转折"
        dim = DIMS.index(dims[0]) if dims else 5
        action = "记录买家认可的卖点，核对后用于商品展示。"
        reply = "感谢您的认可，期待听到更多使用感受！"
        if hits:
            action = PLANS[row["primary"]]["action_steps"][0]
            reply = "很抱歉给您带来困扰。"+REPLIES[dim]
        if hits and dim == 3:
            action += " 核查批次后，在详情页补充实测条件和使用限制。"
        elif hits and dim == 4:
            action += " 在下单区标明实际发货时效及售后入口。"
        left,right = st.columns(2)
        with left:
            html(f'<div class="panel"><div class="hint">综合诊断 · 有效模型 {len(votes)}/3</div>'
                 f'<div class="heading">{risk}</div>{state}<div class="pills">'+
                 "".join(f'<span class="token">{escape(d)}</span>' for d in dims)+'</div>'+
                 highlight(text,[v[0] for v in hits.values()])+'</div>')
        with right:
            html(f'<div class="panel"><b>即时处理与页面整改建议</b><p>{action}</p><b>客服回复参考</b><p>{reply}</p></div>')
    with st.expander("🔍 查看底层三模型预测与词项归因（算法详情）", expanded=False):
        for col,k in zip(st.columns(3),names):
            with col:
                render_result(k,results[k])
        show_features(tokens[0],vectors)


banner = st.empty()
board, issues, single, tech = st.tabs(["商家诊断看板","问题拆解与整改方案","单条评论深度诊断","算法底座与模型评估"])
with board:
    active = controls()
    with banner.container():
        hero(active)
    if active:
        dashboard(active)
    else:
        st.info("请选择评论文件及正文列，点击开始批量诊断。")
with issues:
    if active:
        breakdown(active)
    else:
        st.info("请先在商家诊断看板完成数据导入。")
with single:
    one_review()
with tech:
    view = st.radio("选择技术内容",["模型评估","数据概览","系统性错误分析"], horizontal=True, label_visibility="collapsed")

    if view == "模型评估":
        st.subheader("独立测试集")
        rows = []
        for name, item in report["reports"].items():
            metrics = item["metrics"]
            rows.append({"模型": names[name], "准确率": metrics["accuracy"],
                         "宏平均 F1": metrics["macro avg"]["f1-score"],
                         "差评召回率": metrics["0"]["recall"]})
        display_table(pd.DataFrame(rows))
        selected = st.radio("查看详情", list(names), format_func=names.get, horizontal=True)
        item = report["reports"][selected]
        param = "alpha" if selected == "NB" else "C"
        feat = "字符 n-gram" if item.get("feature") == "char" else "词 n-gram"
        st.caption(f"交叉验证选定 {feat}（最大 n={item['n']}）、{param} = {item['param']}")
        table = pd.DataFrame([item["metrics"][str(i)] for i in range(2)], index=labels)
        table.columns = ["精确率", "召回率", "F1", "样本数"]
        table["样本数"] = table["样本数"].astype(int)
        with st.container(key="detail"):
            scores, matrix = st.columns([1.35, 1])
            with scores:
                st.markdown("**分类指标**")
                display_table(table.reset_index(names="情感"))
            with matrix:
                st.markdown("**混淆矩阵**")
                counts = pd.DataFrame(item["matrix"], index=["实际负面", "实际正面"],
                                      columns=["预测负面", "预测正面"])
                display_table(counts.reset_index(names="类别"), "matrix")
        with st.expander("三折交叉验证 · Macro-F1（含词 / 字符特征对比）"):
            cv = pd.read_csv(OUT / "cv.csv")
            cv = cv[cv.model.eq(selected)].drop(columns="model")
            cv["feature"] = cv["feature"].map({"word": "词", "char": "字符"})
            cv.columns = ["特征", "最大词组长度", param, "训练均值", "验证均值", "验证标准差"]
            display_table(cv)

        def f1_of(name):
            return report["reports"][name]["metrics"]["macro avg"]["f1-score"]

        st.subheader("方法对比：三种分类模型")
        st.caption("三种模型分属不同学习范式，在文本分类中各有适用条件；同时比较词级与字符级特征。")
        st.markdown("""
    <div class="methods">
      <div class="method-card">
        <h4>多项式朴素贝叶斯（NB）</h4>
        <div class="sub">生成式模型 · 基于贝叶斯定理与特征条件独立假设</div>
        <p><b>特点：</b>估计每个类别下各词的生成概率，训练只需统计词频，速度极快、对高维稀疏文本友好；在小样本上也能给出稳定结果。</p>
        <p><b>适用条件：</b>特征近似独立、词汇量大的短文本场景（如商品评论）；作为快速基线尤其合适。</p>
        <p><b>局限：</b>条件独立假设在现实中难以成立，会忽略词序与搭配；输出概率常偏向极端，置信度校准较差。</p>
      </div>
      <div class="method-card">
        <h4>逻辑回归（LR）</h4>
        <div class="sub">判别式模型 · 直接学习最大化类别后验概率的线性边界</div>
        <p><b>特点：</b>为每个词学习一个权重，能体现特征对情感的方向与强度；带 L2 正则时泛化稳健，概率输出经过 sigmoid 变换、校准更好。</p>
        <p><b>适用条件：</b>特征与类别关系近似线性可分、样本量较充足、需要可解释权重或可靠概率的场景。</p>
        <p><b>局限：</b>对特征尺度与正则化强度敏感，需调参；训练成本高于 NB，特征维度极高时更易过拟合。</p>
      </div>
      <div class="method-card">
        <h4>线性支持向量机（SVM）</h4>
        <div class="sub">判别式模型 · 以最大间隔划分，关注类别边界附近的样本</div>
        <p><b>特点：</b>求解使正负样本间隔最大的线性超平面，对高维稀疏文本效果好、泛化能力强；本项目用 CalibratedClassifierCV 包装以输出概率。</p>
        <p><b>适用条件：</b>样本量大、特征维度高、两类边界较清晰的场景；文本分类是其经典应用。</p>
        <p><b>局限：</b>不直接产出概率（需额外校准）；对参数 C 与特征缩放敏感，训练成本高于 NB。</p>
      </div>
    </div>
    """, unsafe_allow_html=True)
        st.markdown(
            f'<div class="method-note"><b>本项目结论：</b>'
            f'NB（宏平均 F1 {f1_of("NB"):.1%}）、LR（{f1_of("LR"):.1%}）、SVM（{f1_of("SVM"):.1%}）'
            f'表现接近，说明该情感二分类任务区分度高、线性模型与词袋/TF-IDF 特征已足够——评论里的情感词信号强，'
            f'简单模型即可达到较好效果。NB 训练最快、适合作为基线；LR 权重可解释、概率可靠；'
            f'SVM 间隔最大化、泛化稳健。三者用同一套分层分组划分与交叉验证公平对比，'
            f'每种模型还自动在词 n-gram 与字符 n-gram 中选优（字符特征对未登录词与错别字更鲁棒）。'
            f'</div>', unsafe_allow_html=True)

        st.subheader("配对显著性检验 · McNemar")
        st.caption("在同一批测试样本上比较两模型“一对一错”的配对数量。p 值小于 0.05 才认为两者正确率有显著差异。")
        mc = json.loads((OUT / "mcnemar.json").read_text(encoding="utf8"))
        st_data = json.loads((OUT / "stability.json").read_text(encoding="utf8"))
        mc_table = pd.DataFrame([
            {"模型 A": names[r["a"]], "模型 B": names[r["b"]],
             "A 对 B 错": r["a_only"], "A 错 B 对": r["b_only"],
             "卡方": f"{r['chi2']:.4f}", "p 值": f"{r['p']:.4f}",
             "结论": "差异显著" if r["significant"] else "无显著差异"}
            for r in mc["pairs"]
        ])
        display_table(mc_table)
        n_sig = sum(r["significant"] for r in mc["pairs"])
        if n_sig == 0:
            st.markdown(
                f'<div class="method-note"><b>检验结论：</b>三组两两检验的 p 值均远大于 {mc["alpha"]:.2f}'
                f'（NB vs LR p={mc["pairs"][0]["p"]:.4f}、NB vs SVM p={mc["pairs"][1]["p"]:.4f}、'
                f'LR vs SVM p={mc["pairs"][2]["p"]:.4f}），说明三个模型的正确率差异<b>均不显著</b>，'
                f'统计意义上表现相当。结合三者几乎一致的 F1，可认为该任务下任一模型都能取得相近效果，'
                f'选型时可更多考虑训练速度（NB 最快）或概率与权重的可解释性（LR）。</div>',
                unsafe_allow_html=True)
        else:
            st.markdown(
                f'<div class="method-note"><b>检验结论：</b>共 {n_sig} 组模型对的正确率差异达到显著水平'
                f'（p &lt; {mc["alpha"]:.2f}），详见上表。</div>', unsafe_allow_html=True)

        st.subheader("多次划分稳定性")
        st.caption(f"固定各模型的最优配置，在 {st_data['n_seeds']} 个随机种子的分层分组划分上重复训练评估，"
                   "观察 Macro-F1 是否依赖某一次幸运划分。")
        st_table = pd.DataFrame([
            {"模型": names[name],
             "F1 均值": f"{v['mean']:.4f}",
             "标准差": f"± {v['std']:.4f}",
             "最低": f"{v['min']:.4f}",
             "最高": f"{v['max']:.4f}"}
            for name, v in st_data["summary"].items()
        ])
        display_table(st_table)
        max_std = max(v["std"] for v in st_data["summary"].values())
        st.markdown(
            f'<div class="method-note"><b>稳定性结论：</b>在 {st_data["n_seeds"]} 次不同划分下，'
            f'三个模型的 Macro-F1 标准差最大仅 {max_std:.4f}（{max_std:.2%}），波动极小，'
            f'说明当前结果稳健、不依赖单次数据划分的偶然性。结合上方 McNemar 检验三者差异不显著，'
            f'可确认三种模型在本任务上表现相当且稳定。</div>', unsafe_allow_html=True)
        with st.expander("各次划分明细"):
            detail = pd.DataFrame(st_data["runs"])
            detail.columns = ["随机种子", "训练数", "测试数", "NB", "LR", "SVM"]
            for c in ["NB", "LR", "SVM"]:
                detail[c] = detail[c].map("{:.4f}".format)
            display_table(detail)

        st.subheader("测试集评论")
        cases = pd.read_csv(prediction_path)
        mode = st.radio("筛选样例", ["当前模型误判", "三模型判断不同", "全部"], horizontal=True)
        if mode == "当前模型误判":
            cases = cases[cases[selected] != cases.label]
        elif mode == "三模型判断不同":
            cases = cases[cases[["NB", "LR", "SVM"]].nunique(axis=1) > 1]
        st.caption(f"共 {len(cases)} 条，展示前 10 条")
        for row in cases.head(10).itertuples():
            with st.container(key=f"case_{row.Index}"):
                st.markdown(f'<div class="case-text">{escape(row.review)}</div>', unsafe_allow_html=True)
                st.caption(f"{row.cat} · 真实 {labels[row.label]} · 贝叶斯 {labels[row.NB]} · "
                           f"逻辑回归 {labels[row.LR]} · SVM {labels[row.SVM]}")

    elif view == "数据概览":
        st.subheader("商品评论清洗与划分")
        data = pd.read_csv(OUT / "samples.csv")
        categories = pd.crosstab(data.cat, data.label).rename(columns=dict(enumerate(labels))).rename_axis("品类")
        bins = pd.cut(data.length, [0, 10, 20, 50, 100, 200, float("inf")],
                      labels=["1–10", "11–20", "21–50", "51–100", "101–200", "201+"])
        lengths = bins.value_counts().sort_index().rename_axis("字符数").reset_index(name="评论数")
        stages, charts = st.columns([1, 1.8])
        with stages:
            summary = pd.DataFrame(report["counts"].items(), columns=["处理阶段", "数量"])
            summary["数量"] = summary["数量"].map("{:,}".format)
            display_table(summary)
        with charts, st.container(key="charts"):
            st.markdown("**各品类正负评论数**")
            distribution = categories.reset_index().melt("品类", var_name="情感", value_name="评论数")
            bars = alt.Chart(distribution).mark_bar().encode(
                y=alt.Y("品类:N", title="商品品类"),
                x=alt.X("评论数:Q", title="评论数（条）", axis=alt.Axis(tickCount=5, format=",d")),
                color=alt.Color("情感:N", scale=alt.Scale(domain=labels, range=["#EF4444", "#10B981"]),
                                legend=alt.Legend(orient="top", title=None)),
                tooltip=["品类", "情感", "评论数"],
            ).properties(height=285)
            show_chart(bars)
            st.markdown("**清洗后评论长度分布（字符数）**")
            histogram = alt.Chart(lengths).mark_bar(color="#416adb", cornerRadiusTopLeft=4,
                                                   cornerRadiusTopRight=4).encode(
                x=alt.X("字符数:N", sort=None, axis=alt.Axis(labelAngle=0), title="字符数区间"),
                y=alt.Y("评论数:Q", title="评论数（条）", scale=alt.Scale(zero=True),
                        axis=alt.Axis(format=",d", tickCount=6)),
                tooltip=["字符数", "评论数"],
            ).properties(height=165)
            show_chart(histogram)


    else:
        st.subheader("误判的系统性分析")
        st.caption("在独立测试集上，统计三模型均误判的样本，从领域词汇、反讽与否定等角度分析情感识别的难点。")
        ea_path = OUT / "error_analysis.json"
        if not ea_path.exists():
            st.info("缺少 results/error_analysis.json，请重新运行 python train.py 生成。")
        else:
            ea = json.loads(ea_path.read_text(encoding="utf8"))
            with st.container(key="error-metrics"):
                c1, c2, c3 = st.columns(3)
                c1.metric("测试集评论", f"{ea['total']:,}", border=True)
                c2.metric("三模型均误判", f"{ea['all_err']:,}",
                          f"{ea['all_err']/ea['total']:.1%} 占比", delta_color="off", border=True)
                c3.metric("模型判断分歧", f"{ea['disagree']:,}",
                          f"{ea['disagree']/ea['total']:.1%} 占比", delta_color="off", border=True)

            st.markdown("**不同品类的错误率 · 领域词汇影响**")
            st.caption("错误率越高的品类，往往含有更多需要领域知识才能正确判断的情感表达。")
            cats = pd.DataFrame(ea["cats"])
            # 按三模型平均错误率排序，避免单一模型主导品类顺序
            cats["平均错误率"] = cats[["nb_rate", "lr_rate", "svm_rate"]].mean(axis=1)
            cat_order = cats.sort_values("平均错误率", ascending=False).cat.tolist()
            cats_melt = cats.melt(id_vars=["cat", "n"],
                                  value_vars=["nb_rate", "lr_rate", "svm_rate"],
                                  var_name="模型", value_name="错误率")
            cats_melt["模型"] = cats_melt["模型"].map(
                {"nb_rate": "朴素贝叶斯", "lr_rate": "逻辑回归", "svm_rate": "SVM"})
            # 分组并排条形图：每个模型单独一根条，错误率各自从 0 起，不再相加堆叠
            bars = alt.Chart(cats_melt).mark_bar(cornerRadiusEnd=2).encode(
                x=alt.X("错误率:Q", axis=alt.Axis(format=".1%"), title="错误率"),
                y=alt.Y("cat:N", sort=cat_order, title="商品品类"),
                yOffset=alt.YOffset("模型:N"),
                color=alt.Color("模型:N",
                                scale=alt.Scale(domain=["朴素贝叶斯", "逻辑回归", "SVM"],
                                                range=["#f0a132", "#10B981", "#416adb"]),
                                legend=alt.Legend(orient="top", title=None)),
                tooltip=[alt.Tooltip("cat:N", title="商品品类"), "模型",
                         alt.Tooltip("错误率:Q", format=".1%", title="错误率"),
                         alt.Tooltip("n:Q", title="样本数", format=",")],
            ).properties(height=500)
            show_chart(bars)
            st.markdown(
                f"可以看到品类间错误率差异明显（{cats.nb_rate.min():.1%} ~ {cats.nb_rate.max():.1%}）。"
                "书籍、热水器等品类错误率偏高：书评里大量出现“遗憾、删节、错别字、装订”等评价用词，"
                "其情感极性依赖具体语境而非词本身；而评论数较多的日用品品类情感表达更直白，错误率较低。"
                "这说明同一套通用词表难以覆盖各领域特有的情感词，是领域迁移中的典型难点。")

            st.markdown("**误判的语言现象分布**")
            kinds = ea["kinds"]
            kind_df = pd.DataFrame(sorted(kinds.items(), key=lambda x: -x[1]),
                                   columns=["现象", "数量"])
            kind_df["占比"] = (kind_df["数量"] / kind_df["数量"].sum()).map("{:.1%}".format)
            display_table(kind_df)

            st.markdown("**代表性误判样例**")
            st.caption("以下均为三种模型同时判错的真实测试集评论，按主要语言现象归类。")
            for kind, items in ea["samples"].items():
                if not items:
                    continue
                with st.expander(f"{kind}（{kinds.get(kind, 0)} 条）"):
                    for s in items:
                        truth = labels[s["label"]]
                        nb, lr, svm = labels[s["nb"]], labels[s["lr"]], labels[s["svm"]]
                        st.markdown(f'<div class="case-text">{escape(s["text"])}</div>',
                                    unsafe_allow_html=True)
                        st.caption(f"{s['cat']} · 真实 {truth} · 贝叶斯 {nb} · 逻辑回归 {lr} · SVM {svm}")
                        if kind == "转折/反讽":
                            st.caption("👉 先扬后抑（或先抑后扬），转折词后的内容才决定真实情感，"
                                       "词袋模型把前后情感词一视同仁，因而误判。")
                        elif kind == "否定处理":
                            st.caption("👉 否定词与情感词组合会反转极性，但“没那么多数据”“不实用”等"
                                       "表达中否定与褒义词共存，线性模型难以准确捕捉其组合语义。")
            st.markdown(
                "**小结**：反讽与转折依赖语序和上下文，否定词会改变情感极性，领域词的含义随品类变化——"
                "这三类现象都超出了词袋/TF-IDF“忽略词序、只看词频”的表达能力，是 NB、LR、SVM 三种模型共同的短板。"
                "本项目引入的字符 n-gram 特征虽能缓解未登录词与错别字问题，但仍无法真正理解语序与语义。"
                "进一步改进方向包括否定词处理规则、预训练词向量或上下文模型（如 BERT），"
                "以及在特定领域上补充标注数据进行微调。")
