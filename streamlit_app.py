"""
streamlit_app.py
Dashboard untuk model repeat purchase (v2).

Halaman:
    /       Findings         : temuan utama, bukti, dan rekomendasi
    /score  Check a customer : peluang satu customer belanja lagi dalam 90 hari
    /list   Rank a list      : data contoh (customer asli Jun 2018) atau upload CSV jadi daftar prioritas

Jalankan lokal:
    uvicorn src.api.main:app --reload     # opsional
    streamlit run streamlit_app.py

Scoring lewat API kalau API berjalan (env var API_URL, default http://127.0.0.1:8000).
Kalau API tidak ada (misalnya di Streamlit Community Cloud), dashboard memuat model v2
sendiri lewat src/serving/repeat.py, modul yang juga dipakai API, jadi hasilnya identik.
Halaman Findings tidak butuh API: datanya dibaca dari outputs/ dan r/.

Alasan desain:
    - Satu kotak kecil = satu customer. Peluangnya kecil (0,57% sampai sekitar 6%), dan jumlah
      kotak lebih mudah dibaca daripada persentase kecil.
    - Biru #0958A7 dan judul Poppins sama dengan portofolio pembuatnya. Biru hanya dipakai untuk
      customer yang kembali, model yang dipakai, dan aksi utama.
    - Menu di atas, bukan sidebar: hanya ada tiga halaman, dan lebar layar lebih berguna untuk isi.
"""
from __future__ import annotations

import json
import math
import os
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st

from src.serving.repeat import RepeatScorer

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
ROOT = Path(__file__).parent
REPO_URL = "https://github.com/FarahAuliaKirana/repeat-purchase-prediction"

SEGMENT_ORDER = ["top1pct", "top5pct", "top10pct", "rest"]
# Segmen API bersifat eksklusif: top5pct = peringkat 1–5% (tidak termasuk top 1%), dst.
SEGMENT_TEXT = {"top1pct": "Top 1%", "top5pct": "Top 1 to 5%", "top10pct": "Top 5 to 10%",
                "rest": "Below the top 10%"}
MODEL_LABELS = {"rfm_logreg": "Logistic regression", "xgboost": "XGBoost",
                "recency_rule": "Recency rule"}
PERIOD_LABELS = {"2017-12-01": "Dec 2017", "2018-03-01": "Mar 2018", "2018-06-01": "Jun 2018"}
REQUIRED = ["customer_id", "recency_days", "frequency", "monetary", "tenure_days"]

# Contoh customer realistis (rentang nilai umum di data Olist)
EXAMPLES = {
    "a regular": {"frequency": 3, "recency": 25, "tenure": 300, "monetary": 450},
    "a new buyer": {"frequency": 1, "recency": 10, "tenure": 10, "monetary": 120},
    "someone quiet for 8 months": {"frequency": 1, "recency": 250, "tenure": 250, "monetary": 90},
}
# Batas input mengikuti data: order terbanyak 5, usia order sampai 605 hari, belanja sampai 3.560 BRL.
MAX_ORDERS, MAX_DAYS, MAX_SPEND = 5, 600, 3500
# Langkah slider makin lebar di angka besar, karena median belanja hanya 107 BRL.
SPEND_STEPS = [10, 20, 30, 40, 50, 60, 75, 90, 105, 120, 150, 200, 250, 300, 350, 450, 600, 800, 1000,
               1500, 2000, 2500, 3500]
# Rata-rata Juni 2018 dari kurs referensi ECB, sesuai periode uji. Hanya untuk pembanding di layar.
BRL_PER_USD = 3.772

st.set_page_config(page_title="Olist repeat purchase", layout="wide")

DARK = st.context.theme.type == "dark"
ACCENT = "#74B3EE" if DARK else "#0958A7"
INK = "#E8ECF0" if DARK else "#1B2229"
MUTED = "#A9B4BF" if DARK else "#55606B"
SOFT = "#8793A0" if DARK else "#6B7681"
LINE = "#39424C" if DARK else "#D8DDE3"
EMPTY = "#36404A" if DARK else "#D5DBE2"

st.markdown(f"""
<style>
    .block-container {{ max-width: 1040px; padding-top: 5rem; padding-bottom: 3rem; }}
    h1 {{ letter-spacing: -0.02em; line-height: 1.15 !important; max-width: 19em; text-wrap: balance; }}
    [data-testid="stHeading"] h2 {{ padding-top: 2.4rem; }}
    .lede {{ font-size: 1.15rem !important; line-height: 1.6; max-width: 40em; }}
    .body {{ line-height: 1.65; max-width: 40em; }}
    .note {{ color: {MUTED}; font-size: 0.9rem !important; line-height: 1.5; max-width: 46em; }}
    .field {{ display: block; width: 100%; height: auto; margin: 0.35rem 0 0.6rem; }}
    .field-head {{ font-weight: 600; }}
    .field-count b {{ font-size: 1.5rem; }}
    .answer {{ font-size: 1.5rem !important; line-height: 1.35; font-weight: 600; margin: 0; }}
    .answer b {{ color: {ACCENT}; font-weight: 700; }}
    [data-testid="stPageLink"] a {{ padding-left: 0; background: none; }}
    [data-testid="stPageLink"] a p {{ color: {ACCENT}; font-weight: 600; text-decoration: underline;
        text-underline-offset: 0.2em; }}
    /* Slider dan angkanya tampil sebagai satu kontrol: angka biru di kanan label bisa langsung diketik */
    [class*="st-key-row_"] [data-testid="stSliderThumbValue"],
    [class*="st-key-row_"] [data-testid="stSliderTickBar"],
    [class*="st-key-row_"] [data-testid="stNumberInput"] button,
    [class*="st-key-row_"] [data-testid="InputInstructions"] {{ display: none; }}
    [class*="st-key-row_"] [data-testid="stNumberInputContainer"],
    [class*="st-key-row_"] [data-testid="stTextInputRootElement"] {{
        background: none; border: 0 !important; border-radius: 0; height: 28px; min-height: 28px; }}
    [class*="st-key-row_"] [data-baseweb="input"], [class*="st-key-row_"] [data-baseweb="base-input"],
    [class*="st-key-row_"] input {{
        background: none; border: 0 !important; outline: 0; }}
    [class*="st-key-row_"] [data-testid="stNumberInputContainer"] input,
    [class*="st-key-row_"] [data-testid="stTextInputRootElement"] input {{
        text-decoration: underline 1px; text-underline-offset: 0.2em; }}
    [class*="st-key-row_"] [data-testid="stNumberInputContainer"]:focus-within,
    [class*="st-key-row_"] [data-testid="stTextInputRootElement"]:focus-within {{
        box-shadow: inset 0 -2px 0 {ACCENT}; }}
    [class*="st-key-row_"] input[type="number"], [class*="st-key-row_"] input[type="text"] {{
        text-align: right; font-variant-numeric: tabular-nums; font-weight: 600; font-size: 1rem;
        color: {ACCENT}; padding: 0 2px; }}
    [class*="st-key-row_"] [data-testid="stSlider"] {{ margin-top: -0.35rem; }}
    .st-key-examples {{ margin-bottom: 0.8rem; column-gap: 1.1rem; row-gap: 0; }}
    .st-key-examples button p {{ color: {ACCENT}; font-size: 1rem; text-decoration: underline; text-underline-offset: 0.2em; }}
    .tablewrap {{ overflow-x: auto; margin: 0.6rem 0 1rem; }}
    table.plain {{ border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }}
    table.plain th, table.plain td {{ border: 0; border-bottom: 1px solid {LINE};
        padding: 0.5rem 0.9rem 0.5rem 0; text-align: right; }}
    table.plain th {{ color: {MUTED}; font-weight: 400; font-size: 0.9rem; vertical-align: bottom; }}
    table.plain th:first-child, table.plain td:first-child {{ text-align: left; }}
    table.plain tr.here td {{ font-weight: 700; color: {ACCENT}; }}
    dl.steps {{ margin: 0.4rem 0 0; max-width: 46em; }}
    dl.steps dt {{ font-weight: 600; margin-top: 1.1rem; }}
    dl.steps dd {{ margin: 0.2rem 0 0; line-height: 1.6; }}
    .footer {{ color: {MUTED}; font-size: 0.88rem; line-height: 1.6; border-top: 1px solid {LINE};
               padding-top: 1rem; margin-top: 3rem; }}
    a:focus-visible, button:focus-visible, summary:focus-visible {{
        outline: 2px solid {ACCENT} !important; outline-offset: 2px; }}
    /* Layar sentuh: judul lebih kecil, target sentuh minimal 44px */
    @media (max-width: 640px) {{
        [data-testid="stHeading"] h1 {{ font-size: 2rem; }}
        [data-testid="stPageLink"] a, [data-testid="stButtonGroup"] button,
        [data-testid="stDownloadButton"] button {{ min-height: 44px; }}
        .st-key-examples button {{ min-height: 44px; }}
        [class*="st-key-row_"] [data-testid="stNumberInputContainer"],
        [class*="st-key-row_"] [data-testid="stTextInputRootElement"],
        [class*="st-key-row_"] input {{ height: 44px; min-height: 44px; }}
    }}
</style>
""", unsafe_allow_html=True)


def html(text: str) -> None:
    st.markdown(text, unsafe_allow_html=True)


def pct(x: float, digits: int = 2) -> str:
    """Persentase dengan pembulatan half-up (0.565% → 0.57%), konsisten dengan README & notebook."""
    q = Decimal(1).scaleb(-digits)
    return f"{Decimal(str(round(x * 100, 10))).quantize(q, rounding=ROUND_HALF_UP)}%"


def field(total: int, hits: int, columns: int) -> str:
    """Satu kotak per customer; yang belanja lagi diwarnai dan dikumpulkan di awal.

    Digambar sebagai dua path SVG, bukan satu elemen per kotak, supaya halaman tetap ringan.
    """
    def squares(start: int, stop: int) -> str:
        return "".join(f"M{i % columns * 11} {i // columns * 11}h8v8h-8z" for i in range(start, stop))

    rows = -(-total // columns)
    return (f'<svg class="field" viewBox="0 0 {columns * 11 - 3} {rows * 11 - 3}" role="img" '
            f'aria-label="{hits} of {total} squares filled">'
            f'<path fill="{ACCENT}" d="{squares(0, hits)}"></path>'
            f'<path fill="{EMPTY}" d="{squares(hits, total)}"></path></svg>')


def plain_table(head: list[str], rows: list[list[str]], here: int | None = None) -> str:
    th = "".join(f"<th>{h}</th>" for h in head)
    body = "".join(f'<tr{" class=here" if i == here else ""}>'
                   + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for i, row in enumerate(rows))
    return (f'<div class="tablewrap"><table class="plain"><thead><tr>{th}</tr></thead>'
            f"<tbody>{body}</tbody></table></div>")


# ---------------------------------------------------------------------------
# Data: semua dari file output project
# ---------------------------------------------------------------------------

@st.cache_data
def load_csv(path: str) -> pd.DataFrame | None:
    fp = ROOT / path
    return pd.read_csv(fp) if fp.exists() else None


METRICS_FILE = ROOT / "outputs" / "metrics_snapshot.json"
MODEL_FILE = ROOT / "outputs" / "model_snapshot_rfm_logreg.pkl"


def file_version(fp: Path) -> float:
    """Waktu ubah file sebagai kunci cache, supaya model baru langsung terpakai tanpa restart."""
    return fp.stat().st_mtime if fp.exists() else 0.0


@st.cache_data
def read_metrics(version: float) -> dict | None:
    return json.loads(METRICS_FILE.read_text()) if version else None


def load_snapshot_metrics() -> dict | None:
    return read_metrics(file_version(METRICS_FILE))


def load_ab_summary() -> dict | None:
    df = load_csv("r/ab_summary.csv")
    return None if df is None else dict(zip(df["key"], df["value"]))


def rest_rate(test: dict) -> float:
    """Repeat rate customer di luar top 10% pada periode uji, dihitung dari recall top 10%."""
    outside = test["n"] - round(test["n"] * 0.10)
    return test["positives"] * (1 - test["recall_top10pct"]) / outside


# ---------------------------------------------------------------------------
# Scoring: lewat API, atau langsung di dashboard
# ---------------------------------------------------------------------------

@st.cache_data(ttl=30, show_spinner=False)
def get_health() -> dict | None:
    try:
        return requests.get(f"{API_URL}/health", timeout=2).json()
    except (requests.RequestException, ValueError):
        return None


@st.cache_resource(show_spinner=False)
def read_scorer(model_version: float, metrics_version: float) -> RepeatScorer | None:
    return RepeatScorer.from_files(MODEL_FILE, METRICS_FILE) if model_version else None


def get_local_scorer() -> RepeatScorer | None:
    """Model v2 yang dimuat di dalam dashboard, dipakai saat API tidak tersedia."""
    return read_scorer(file_version(MODEL_FILE), file_version(METRICS_FILE))


def scoring_mode() -> str | None:
    """'api' kalau API siap, 'local' kalau model ada di repo, None kalau keduanya tidak ada."""
    health = get_health()
    if health and health.get("repeat_model_loaded"):
        return "api"
    return "local" if get_local_scorer() is not None else None


@st.cache_data(ttl=300, show_spinner=False)
def score_batch(customers: tuple[tuple, ...], mode: str, version: float) -> list[dict]:
    """Skor lewat /v2/repeat/score/batch per 1000 baris, atau langsung di dashboard (mode 'local')."""
    rows = [dict(zip(REQUIRED, c)) for c in customers]
    if mode == "local":
        return get_local_scorer().score(rows)
    out = []
    for i in range(0, len(rows), 1000):
        r = requests.post(f"{API_URL}/v2/repeat/score/batch", params={"track": "false"},
                          json={"customers": rows[i:i + 1000]}, timeout=60)
        r.raise_for_status()
        out.extend(r.json()["predictions"])
    return out


def score_or_stop(customers: tuple[tuple, ...]) -> list[dict]:
    """Skor customer. Kalau gagal, tampilkan sebabnya dan langkah berikutnya, lalu hentikan halaman."""
    mode = scoring_mode()
    if mode is None:
        st.error("Scoring is not available because the model file is missing. Run "
                 "`python train_snapshot_pipeline.py` to create it, or start the API with "
                 "`uvicorn src.api.main:app`.")
        st.stop()
    try:
        return score_batch(customers, mode, file_version(MODEL_FILE))
    except requests.HTTPError as e:
        if e.response.status_code == 429:
            st.error("Too many requests in the last minute. Wait a minute, then reload the page.")
        else:
            st.error(f"The API rejected the data: {e.response.text[:300]}")
    except requests.RequestException:
        st.error("The scoring API stopped responding. Reload the page to try again.")
    st.stop()


def footer(scoring: bool = True) -> None:
    """Halaman Findings memakai scoring=False supaya tidak perlu menunggu model dimuat."""
    source = ""
    if scoring:
        source = {"api": "Scores come from the project's FastAPI service.",
                  "local": "Scores are computed inside this app."}.get(scoring_mode(), "Scoring is offline.")
    html('<div class="footer">Built by Farah Aulia Kirana. '
         f'<a href="{REPO_URL}">Code and write-up</a>, '
         f'<a href="{REPO_URL}/blob/main/r/ab_test_design.md">A/B test design in R</a>.<br>'
         "Data: Olist Brazilian E-Commerce public dataset (CC BY-NC-SA 4.0), orders from September "
         f"2016 to August 2018. {source}</div>")


# ═══════════════════════════════════════════════════════════════════════════
# Findings
# ═══════════════════════════════════════════════════════════════════════════

def findings_page() -> None:
    # Tautan lama memakai ?page=score dan ?page=list
    old_link = {"score": SCORE, "list": RANK}.get(st.query_params.get("page"))
    if old_link:
        st.switch_page(old_link)

    st.title("Most Olist customers buy once. Which ones come back?")
    html('<p class="lede">Olist is an online marketplace in Brazil where 96.9% of customers ordered only '
         "once. I built a machine learning model that estimates who is likely to order again within 90 "
         "days, so that a marketing team with a small budget knows whom to contact first. I then tested "
         "it on months it had never seen, and this is how it did in June 2018.</p>")

    backtest = load_csv("outputs/backtest_snapshot.csv")
    metrics = load_snapshot_metrics()
    if backtest is None or metrics is None:
        st.info("The model results are missing. Run `python train_snapshot_pipeline.py --backtest` "
                "to create them, then reload this page.")
        st.stop()
    km = load_csv("r/km_curve.csv")
    ab = load_ab_summary()
    test = metrics["test"]["rfm_logreg"]
    top_n = round(test["n"] * 0.01)
    hits = round(test["precision_top1pct"] * top_n)
    by_chance = round(test["base_rate"] * top_n)

    left, right = st.columns(2, gap="large")
    with left:
        html(f'<div class="field-head">The {top_n} customers the model ranked highest</div>'
             + field(top_n, hits, columns=40)
             + f'<div class="field-count"><b>{hits}</b> ordered again within 90 days</div>')
    with right:
        html(f'<div class="field-head">{top_n} customers picked at random</div>'
             + field(top_n, by_chance, columns=40)
             + f'<div class="field-count"><b>About {by_chance}</b> would order again at the average rate</div>')
    html('<p class="note">Each square is one customer, and blue means that customer ordered again. The '
         f"model ranked {test['n']:,} customers on 1 June 2018 using only the orders placed before that "
         "date, so it could not see who would return. Even in its best group most people do not come "
         "back, which is why the ranking helps to decide whom to contact first but does not promise "
         "that any one person will buy.</p>")

    link1, link2, _ = st.columns([1, 1.35, 1.6])
    with link1:
        st.page_link(SCORE, label="Check one customer")
    with link2:
        st.page_link(RANK, label="Rank 5,000 real customers")

    st.header("Does it beat a simple rule?")
    html('<p class="body">Compared with the average customer, the model\'s top 1% ordered again '
         f"{test['lift_top1pct']:.1f} times as often, a ratio known as lift. One good month could still be "
         "luck, so I repeated the test in three separate periods and compared the model with the obvious "
         "alternative, which is to contact whoever bought most recently.</p>")
    chart_col, text_col = st.columns([1.7, 1], gap="large")
    bt = backtest[backtest["model"].isin(MODEL_LABELS)].copy()
    bt["Model"] = bt["model"].map(MODEL_LABELS)
    bt["Period"] = bt["test_snapshot"].map(PERIOD_LABELS)
    lift = bt.pivot(index="Period", columns="model", values="lift_top1pct")
    lr = lift["rfm_logreg"]
    with chart_col:
        periods = list(PERIOD_LABELS.values())
        colors = alt.Color("Model:N", legend=None, scale=alt.Scale(
            domain=list(MODEL_LABELS.values()), range=[ACCENT, MUTED, SOFT]))
        base = alt.Chart(bt).encode(
            x=alt.X("Period:N", sort=periods, title=None, axis=alt.Axis(labelAngle=0, grid=False),
                    scale=alt.Scale(padding=0.35)),
            y=alt.Y("lift_top1pct:Q", title="Lift (times the average)",
                    scale=alt.Scale(domain=[0, 8])),
            color=colors,
            tooltip=["Model", "Period", alt.Tooltip("lift_top1pct:Q", title="Lift", format=".1f"),
                     alt.Tooltip("pr_auc:Q", title="PR-AUC", format=".4f")])
        names = alt.Chart(bt[bt["Period"] == periods[-1]]).mark_text(
            align="left", dx=12, fontSize=13).encode(
            x=alt.X("Period:N", sort=periods), y="lift_top1pct:Q", text="Model:N", color=colors)
        average = alt.Chart(pd.DataFrame({"y": [1]})).mark_rule(
            strokeDash=[4, 4], color=SOFT).encode(y="y:Q")
        st.altair_chart((average + base.mark_line(strokeWidth=2.5)
                         + base.mark_circle(size=70, opacity=1) + names).properties(
            height=300, padding={"right": 24}), width="stretch",
            alt="Repeat rate of each model's top 1% compared with the average, in three test periods")
    with text_col:
        rule = lift["recency_rule"]
        behind = int((lift["xgboost"] > lr).sum())
        html('<p class="body">The model is a logistic regression, a formula that weighs four facts about '
             "each customer: how many orders they placed, how long ago the first and the last one were, "
             f"and how much they spent. Its top 1% reached a lift of {lr.min():.1f} to {lr.max():.1f} in "
             f"every period, while the recency rule stayed between {rule.min():.1f} and "
             f"{math.floor(rule.max() * 10 + 0.5) / 10}.</p>"
             '<p class="body">I also tried XGBoost, a more complex model that combines many decision '
             f"trees. It came close but was ahead in only {behind} of the {len(lr)} periods, so I kept the "
             "simpler model, which is steadier and easier to explain.</p>")
    html('<p class="note">Each point comes from a model trained only on data from before that period, '
         "which is called an out-of-time test. The dashed line marks the average customer.</p>")

    if km is not None:
        st.header("When do new customers come back?")
        rate = km.set_index("days")["repeat_rate"]
        html('<p class="body">The model says whom to contact, so the next question is when. Among new '
             f"customers, {pct(rate[30])} have ordered again after 30 days, {pct(rate[90])} after 90 days "
             f"and {pct(rate[365])} after a year. The first month alone brings back about as many people as "
             "the following two combined, so that is when I would follow up.</p>")
        km_plot = km.assign(pct=km["repeat_rate"] * 100, lo=km["ci_low"] * 100, hi=km["ci_high"] * 100)
        x = alt.X("days:Q", title="Days since the first order", scale=alt.Scale(domain=[0, 365], nice=False),
                  axis=alt.Axis(values=[0, 30, 90, 180, 365]))
        band = alt.Chart(km_plot).mark_area(opacity=0.18, color=ACCENT).encode(
            x=x, y=alt.Y("lo:Q", title="Ordered again (%)"), y2="hi:Q")
        line = alt.Chart(km_plot).mark_line(color=ACCENT, strokeWidth=2.5).encode(
            x=x, y="pct:Q", tooltip=[alt.Tooltip("days:Q", title="Day"),
                                     alt.Tooltip("pct:Q", title="Ordered again (%)", format=".2f")])
        st.altair_chart((band + line).properties(height=260), width="stretch",
                        alt="Share of new customers who have ordered again, by days since first order")
        html('<p class="note">The curve is a Kaplan-Meier estimate made in R, a method that can include '
             "customers who joined too recently to be followed for a full year. The shaded band is the 95% "
             "confidence interval, and a second order on the same day counts as part of the first "
             "purchase.</p>")

    st.header("What I would do with this")
    html('<p class="body">Together, these results point to a plan for the marketing team.</p>')
    steps = [
        ("Aim for the second order",
         "Customers who have already come back once are about three times as likely to order again as the "
         "average customer, so the second order is the one worth pushing for. A loyalty programme would "
         "come too late, because only 3.1% of customers ever get that far."),
        ("Keep the campaign small",
         "The ranking is strongest at the very top of the list. In the June 2018 test, "
         f"{pct(test['precision_top1pct'], 1)} of the top 1% ordered again, compared with "
         f"{pct(test['precision_top5pct'], 1)} of the top 5% and {pct(test['base_rate'])} of all "
         "customers, so the advantage shrinks as the campaign grows."),
    ]
    if ab:
        steps.append((
            "Test a voucher before offering it to everyone",
            "A voucher might bring more people back, but the only way to know is an A/B test, which compares "
            "customers who receive it with similar customers who do not. Detecting a 20% increase in repeat "
            f"orders would take about {ab['n_total_for_20pct_lift'] / 1000:.0f},000 new customers, or "
            f"{ab['months_for_20pct_lift']:.0f} months of sign-ups, while a three-month test could only "
            f"detect an increase of {ab['mde_relative_3_months'] * 100:.0f}% or more. Cost matters as well, "
            "because at a 30% profit margin a 15% voucher breaks even only if it doubles repeat orders, so "
            "I would try a cheaper offer first."))
    html('<dl class="steps">' + "".join(f"<dt>{t}</dt><dd>{d}</dd>" for t, d in steps) + "</dl>")

    st.header("My first model was measuring the wrong thing")
    html('<p class="body">This is the second version of the project, because the first one looked better '
         "than it was. It reached a ROC-AUC of 0.82 on a scale where 0.5 is a coin flip and 1.0 is "
         "perfect, but it treated anyone whose last order came before 19 July 2018 as a lost customer. "
         "To check it, I used the same data to predict arbitrary purchase dates instead, and it still "
         "scored 0.68 to 0.80. The model had learned when people bought, which says little about whether "
         "they would return.</p>"
         '<p class="body">So I started again. This time I picked a fixed date, gave the model only the '
         "orders before it, and checked who ordered in the 90 days after. The ROC-AUC "
         f"dropped to {test['roc_auc']:.2f}, but that lower number answers the question a marketing team "
         "really has, which is who will come back.</p>")

    coefs = metrics.get("rfm_logreg_coefficients")
    if coefs:
        with st.expander("Which facts raise or lower the score"):
            names = {"log_frequency": "More past orders", "log_recency_days": "Longer since last order",
                     "log_tenure_days": "Longer since first order", "log_monetary": "Higher total spend"}
            cdf = pd.DataFrame({"Factor": [names.get(k, k) for k in coefs], "Effect": list(coefs.values())})
            st.altair_chart(alt.Chart(cdf).mark_bar().encode(
                x=alt.X("Effect:Q", title="Lowers the score  |  Raises the score"),
                y=alt.Y("Factor:N", sort="-x", title=None, axis=alt.Axis(labelLimit=320)),
                color=alt.condition("datum.Effect > 0", alt.value(ACCENT), alt.value(SOFT)),
                tooltip=["Factor", alt.Tooltip("Effect:Q", format=".3f")],
            ).properties(height=alt.Step(36)), width="stretch",
                alt="Effect of each factor on the score")
            html('<p class="note">The bars are the coefficients of the logistic regression, which show how '
                 "strongly each fact pushes the score up or down (per standard deviation, on a log scale). "
                 "They describe the customers who return but do not prove what makes them return, which is "
                 "why a voucher still needs its own test.</p>")
    footer(scoring=False)


# ═══════════════════════════════════════════════════════════════════════════
# Check a customer
# ═══════════════════════════════════════════════════════════════════════════

def apply_example(name: str) -> None:
    st.session_state["customer"] = dict(EXAMPLES[name])


def set_customer(field_name: str, key: str) -> None:
    """Simpan angka dari slider atau kotak ketik. Keduanya diisi ulang dari sini, jadi selalu sama."""
    value = st.session_state[key]
    customer = st.session_state["customer"]
    if value is None:  # kotak dikosongkan: kembali ke angka sebelumnya
        return
    customer[field_name] = int(value)
    # Order pertama tidak bisa lebih baru dari order terakhir: yang diubah mendorong satunya
    if customer["tenure"] < customer["recency"]:
        other = "recency" if field_name == "tenure" else "tenure"
        customer[other] = customer[field_name]


def set_spend(key: str) -> None:
    value = st.session_state[key]
    if isinstance(value, str):  # terima "450", "1,250", "1.250", dan "120.50"
        digits = re.sub(r"\D", "", re.sub(r"[.,]\d{1,2}$", "", value.strip()))
        if not digits or "-" in value:
            return
        value = int(digits)
    st.session_state["customer"]["monetary"] = min(value, MAX_SPEND)


def number_row(label: str, field_name: str, low: int, high: int, unit: str = "") -> int:
    """Label dan angka yang bisa diketik di satu baris, slider di bawahnya."""
    value = st.session_state["customer"][field_name]
    box, slider = f"{field_name}_box", f"{field_name}_slider"
    st.session_state[box] = st.session_state[slider] = value
    with st.container(gap=None, key=f"row_{field_name}"):
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            st.markdown(label, width="content")
            with st.container(horizontal=True, width="content", gap="xsmall", vertical_alignment="center"):
                st.number_input(f"{label} {unit}".strip(), low, high, key=box, step=1, width=40,
                                label_visibility="collapsed", on_change=set_customer,
                                args=(field_name, box))
                if unit:
                    st.markdown(unit, width="content")
        st.slider(f"{label}, slider", low, high, key=slider, label_visibility="collapsed",
                  on_change=set_customer, args=(field_name, slider))
    return value


def spend_row() -> float:
    spend = st.session_state["customer"]["monetary"]
    st.session_state["spend_box"] = f"{spend:,}"
    st.session_state["spend_slider"] = min(SPEND_STEPS, key=lambda v: abs(v - spend))
    with st.container(gap=None, key="row_spend"):
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            st.markdown("Total spent", width="content")
            with st.container(horizontal=True, width="content", gap="xsmall", vertical_alignment="center"):
                st.text_input("Total spent in BRL", key="spend_box", width=52,
                              label_visibility="collapsed", on_change=set_spend, args=("spend_box",))
                st.markdown("BRL", width="content")
        st.select_slider("Total spent, slider", SPEND_STEPS, key="spend_slider",
                         label_visibility="collapsed", on_change=set_spend, args=("spend_slider",))
    html(f'<p class="note">Olist prices are in Brazilian reais (BRL), so this is about '
         f"{round(spend / BRL_PER_USD):,} US dollars at the June 2018 rate.</p>")
    return float(spend)


def score_page() -> None:
    st.title("Will this customer order again?")
    html('<p class="lede">Move a slider or type a number to describe a customer, and the model '
         "estimates their chance of ordering again in the next 90 days.</p>")

    metrics = load_snapshot_metrics()
    if metrics is None:
        st.info("The model results are missing. Run `python train_snapshot_pipeline.py` to create them, "
                "then reload this page.")
        st.stop()
    test = metrics["test"]["rfm_logreg"]
    segments = {s["segment"]: s for s in metrics["segments"]["rfm_logreg"]}

    if "customer" not in st.session_state:
        apply_example(next(iter(EXAMPLES)))
    with st.container(horizontal=True, vertical_alignment="center", gap="small", key="examples"):
        st.markdown("Start from", width="content")
        for name in EXAMPLES:
            st.button(name, type="tertiary", on_click=apply_example, args=(name,))

    inputs, result = st.columns([1.2, 1.7], gap="large")
    with inputs:
        frequency = number_row("Orders so far", "frequency", 1, MAX_ORDERS)
        recency = number_row("Last order", "recency", 0, MAX_DAYS, "days ago")
        # Satu order: order pertama = order terakhir
        tenure = (number_row("First order", "tenure", 0, MAX_DAYS, "days ago") if frequency > 1
                  else recency)
        monetary = spend_row()

    with result:
        scored = score_or_stop((("customer", recency, frequency, monetary, tenure),))[0]
        p, seg = scored["repeat_probability"], scored["segment"]
        per_1000, avg_1000 = round(p * 1000), round(test["base_rate"] * 1000)
        html(f'<p class="answer">Of 1,000 customers like this, about <b>{per_1000}</b> would '
             "order again.</p>" + field(1000, per_1000, columns=50)
             + f'<p class="note">That is a chance of {pct(p)}, compared with '
             f"{pct(test['base_rate'])} for the average customer, or about {avg_1000} in 1,000.</p>")

    st.header("Is that worth a campaign?")
    if seg == "rest":
        verdict = ("Probably not based on the score alone, because this customer falls below the top 10%, "
                   "where people order again slightly less often than average.")
    else:
        verdict = (f"This customer is in the <b>{SEGMENT_TEXT[seg]}</b> group. In the June 2018 test, "
                   f"{pct(scored['segment_precision'], 1)} of that group ordered again, which is "
                   f"{scored['segment_lift']:.1f} times the average.")
    html(f'<p class="body">{verdict} The score estimates who is likely to return without any offer, so '
         "finding out whether a voucher would change that still takes an A/B test.</p>")
    calibration = metrics["calibration"]
    groups = {c["segment"]: c for c in calibration["by_segment"]}
    rows = [[SEGMENT_TEXT[s], f"{pct(segments[s]['min_score'])} or more" if s in segments else "Lower",
             pct(groups[s]["predicted_rate"], 1), pct(groups[s]["observed_rate"], 1)]
            for s in SEGMENT_ORDER if s in groups]
    html(plain_table(["Group", "Estimated chance", "Average estimate", "Ordered again"], rows,
                     here=SEGMENT_ORDER.index(seg)))
    total, top = calibration["after"], groups["top1pct"]
    html('<p class="body">The last two columns show how far you can trust the percentage, a check known as '
         f"calibration. For the top 1%, the model expected {top['expected_repeats']:.0f} customers to order "
         f"again and {top['observed_repeats']} did. Across all {total['n']:,} customers it expected "
         f"{total['expected_repeats']:.0f} and {total['observed_repeats']} did, because repeat buying kept "
         "falling after the model was trained. The ranking still holds, so use it to decide whom to contact "
         "first and expect the percentage to run somewhat high outside that group.</p>")

    st.header("What happens if they stay quiet?")
    days = sorted({0, 2, 5, 10, *range(15, 361, 15), 365, min(recency, 365)})
    curve = score_or_stop(tuple(("what-if", d, frequency, monetary,
                                 d if frequency == 1 else max(tenure, d)) for d in days))
    cdf = pd.DataFrame({"Days": days, "Chance": [c["repeat_probability"] * 100 for c in curve]})
    line = alt.Chart(cdf).mark_line(color=ACCENT, strokeWidth=2.5).encode(
        x=alt.X("Days:Q", title="Days since the last order", scale=alt.Scale(domain=[0, 365], nice=False)),
        y=alt.Y("Chance:Q", title="Chance of ordering again (%)", scale=alt.Scale(zero=True)),
        tooltip=[alt.Tooltip("Days:Q", title="Days since last order"),
                 alt.Tooltip("Chance:Q", title="Chance (%)", format=".2f")])
    layers = line
    if recency <= 365:
        now = pd.DataFrame({"Days": [recency], "Chance": [p * 100], "Label": ["Today"]})
        dot = alt.Chart(now).mark_circle(color=INK, size=110, opacity=1).encode(x="Days:Q", y="Chance:Q")
        label = alt.Chart(now).mark_text(color=INK, align="left", dx=10, dy=-10, fontSize=13).encode(
            x="Days:Q", y="Chance:Q", text="Label:N")
        layers = line + dot + label
    st.altair_chart(layers.properties(height=260), width="stretch",
                    alt="Estimated chance of ordering again as days since the last order increase")
    html('<p class="note">The line shows how the chance changes as the days pass, while the number of '
         "orders and the total spent stay the same.</p>")
    footer()


# ═══════════════════════════════════════════════════════════════════════════
# Rank a list
# ═══════════════════════════════════════════════════════════════════════════

def read_upload(uploaded) -> pd.DataFrame:
    """Baca dan periksa CSV. Kalau ada masalah, tunjukkan barisnya lalu hentikan halaman."""
    try:
        df = pd.read_csv(uploaded, dtype={"customer_id": str})
    except ValueError:  # termasuk file kosong, format rusak, dan encoding yang salah
        st.error("This file could not be read as a CSV. Save it as CSV (UTF-8) and upload it again.")
        st.stop()
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        st.error(f"Missing columns: {', '.join(missing)}. The template above shows the expected format.")
        st.stop()
    if df.empty:
        st.error("The file has column names but no customers. Add at least one row and upload it again.")
        st.stop()
    raw = df[REQUIRED]
    df = raw.copy()
    for c in REQUIRED[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce").replace([float("inf"), float("-inf")], float("nan"))
    not_number = df[REQUIRED[1:]].isna().any(axis=1)
    out_of_range = (df[["recency_days", "monetary", "tenure_days"]] < 0).any(axis=1) | (df["frequency"] < 1)
    dates = (df["tenure_days"] < df["recency_days"]) | (
        (df["frequency"] == 1) & (df["tenure_days"] != df["recency_days"]))
    problems = [(not_number, "Rows with an empty or non-numeric value"),
                (~not_number & out_of_range, "Rows with a negative value or fewer than one order"),
                (~not_number & ~out_of_range & dates,
                 "Rows where the first order is more recent than the last, or where a one-order "
                 "customer has two different dates")]
    if any(mask.any() for mask, _ in problems):
        for mask, text in problems:
            if mask.any():
                st.error(f"{text} ({int(mask.sum()):,} found).")
        bad = raw[not_number | out_of_range | dates].head(20)
        html('<p class="note">Fix these rows and upload the file again. Up to 20 are shown, numbered as '
             "in a spreadsheet.</p>")
        st.dataframe(bad.set_index(bad.index + 2), width="stretch")
        st.stop()
    return df


def rank_page() -> None:
    st.title("Who should you contact first?")
    html('<p class="lede">The model ranks a customer list by the chance of another order in the '
         "next 90 days, so you can download the group you want to contact.</p>")

    demo = load_csv("outputs/demo_customers_2018-06.csv")
    sources = ["Sample from June 2018", "Your own CSV"] if demo is not None else ["Your own CSV"]
    source = st.segmented_control("Customers to rank", sources, default=sources[0], required=True)

    actual = None
    if source == "Your own CSV":
        html('<p class="body">The file needs five columns, measured on the day you run it: '
             + ", ".join(f"<code>{c}</code>" for c in REQUIRED)
             + ". If a customer has only one order, <code>tenure_days</code> and "
               "<code>recency_days</code> are the same number.</p>")
        template = pd.DataFrame([["cust_001", 12, 3, 420.0, 300], ["cust_002", 45, 1, 89.9, 45],
                                 ["cust_003", 200, 2, 150.0, 410]], columns=REQUIRED)
        st.download_button("Download a template", template.to_csv(index=False).encode(),
                           "repeat_purchase_template.csv", "text/csv")
        uploaded = st.file_uploader("Customer list (CSV)", type=["csv"])
        if uploaded is None:
            footer()
            return
        df = read_upload(uploaded)
    else:
        df = demo[REQUIRED].copy()
        actual = demo["ordered_again_90d"]
        html(f'<p class="note">These are {len(df):,} real customers drawn at random, as they were on '
             "1 June 2018. The model never saw what happened next, so the ranking can be checked against "
             "who really ordered again.</p>")

    with st.spinner(f"Ranking {len(df):,} customers"):
        scores = score_or_stop(tuple(
            (str(r.customer_id), int(r.recency_days), int(r.frequency), float(r.monetary),
             int(r.tenure_days)) for r in df.itertuples(index=False)))
    # Urutan hasil sama dengan urutan input, jadi customer_id ganda tetap aman
    df = df.reset_index(drop=True)
    df["chance"] = [s["repeat_probability"] * 100 for s in scores]
    df["segment"] = [s["segment"] for s in scores]
    if actual is not None:
        df["returned"] = actual.to_numpy()

    counts = df["segment"].value_counts().reindex(SEGMENT_ORDER, fill_value=0)
    priority = int(counts.drop("rest").sum())
    html(f'<p class="answer"><b>{priority:,}</b> of {len(df):,} customers score high enough for the '
         "model\'s top 10%.</p>")
    if actual is not None and 0 < priority < len(df):
        is_rest = df["segment"] == "rest"
        html(f'<p class="body">{int(df.loc[~is_rest, "returned"].sum())} of them ordered again '
             f'({pct(df.loc[~is_rest, "returned"].mean(), 1)}), compared with '
             f'{int(df.loc[is_rest, "returned"].sum())} of the other {int(is_rest.sum()):,} '
             f'({pct(df.loc[is_rest, "returned"].mean(), 1)}).</p>')

    options = [s for s in SEGMENT_ORDER if counts[s]]
    preferred = [s for s in options if s != "rest"] or options
    shown = st.segmented_control("Groups to show", options, selection_mode="multi", default=preferred,
                                 format_func=lambda s: f"{SEGMENT_TEXT[s]} ({counts[s]:,})")
    if not shown:
        html('<p class="note">No group is selected, so pick at least one to see its customers.</p>')
    else:
        out = df[df["segment"].isin(shown)].sort_values("chance", ascending=False, kind="stable")
        view = pd.DataFrame({
            "Customer": out["customer_id"], "Chance": out["chance"],
            "Group": out["segment"].map(SEGMENT_TEXT), "Orders": out["frequency"],
            "Days since last order": out["recency_days"], "Total spent (BRL)": out["monetary"]})
        if actual is not None:
            view["Ordered again"] = out["returned"].map({1: "Yes", 0: "No"})
        st.dataframe(view, width="stretch", hide_index=True, height=min(400, 38 + 35 * len(view)),
                     column_config={
                         "Customer": st.column_config.TextColumn(width="small"),
                         "Chance": st.column_config.NumberColumn(format="%.2f%%"),
                         "Total spent (BRL)": st.column_config.NumberColumn(format="%.2f")})
        st.download_button(f"Download these {len(view):,} customers",
                           view.rename(columns={"Chance": "Chance (%)"}).to_csv(index=False).encode(),
                           "ranked_customers.csv", "text/csv", type="primary")

    metrics = load_snapshot_metrics()
    if metrics:
        st.header("How often does each group order again?")
        rates = {s["segment"]: s["precision"] for s in metrics["segments"]["rfm_logreg"]}
        rates["rest"] = rest_rate(metrics["test"]["rfm_logreg"])
        head = ["Group", "Customers here", "Ordered again in the full June 2018 test"]
        rows = [[SEGMENT_TEXT[s], f"{counts[s]:,}", pct(rates[s], 1)] for s in SEGMENT_ORDER]
        note = "The groups do not overlap, so the top 1 to 5% leaves out the top 1%."
        if actual is not None:
            head.append("Ordered again in this sample")
            for row, s in zip(rows, SEGMENT_ORDER):
                group = df.loc[df["segment"] == s, "returned"]
                row.append(f"{int(group.sum())} ({pct(group.mean(), 1)})" if len(group) else "None here")
            note += (f" Only {int(df['returned'].sum())} people in this sample ordered again, so the full "
                     "test is a better guide than the last column.")
        html(plain_table(head, rows) + f'<p class="note">{note}</p>')
    footer()


FINDINGS = st.Page(findings_page, title="Findings", default=True)
SCORE = st.Page(score_page, title="Check a customer", url_path="score")
RANK = st.Page(rank_page, title="Rank a list", url_path="list")
st.navigation([FINDINGS, SCORE, RANK], position="top").run()
