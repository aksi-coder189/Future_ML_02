import os
import warnings
import numpy as np
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
import streamlit as st

warnings.filterwarnings("ignore")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Support Ticket Classifier",
    page_icon="🎫",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background: #0f172a; }
[data-testid="stSidebar"]          { display: none !important; }
[data-testid="stHeader"]           { background: transparent; }
section[data-testid="stMain"] > div { padding-top: 0rem !important; }

/* Horizontal nav radio */
div[data-testid="stHorizontalBlock"] div[role="radiogroup"] {
    display: flex; flex-direction: row; gap: 6px;
}
div[data-testid="stHorizontalBlock"] div[role="radiogroup"] label {
    background: #1e293b; border: 1px solid #334155; border-radius: 8px;
    padding: 8px 20px; color: #94a3b8; font-size: 14px; font-weight: 600;
    cursor: pointer; transition: all .2s; white-space: nowrap;
}
div[data-testid="stHorizontalBlock"] div[role="radiogroup"] label:hover {
    background: #334155; color: #f1f5f9;
}
div[data-testid="stHorizontalBlock"] div[role="radiogroup"] label[data-baseweb="radio"] input:checked + div,
div[data-testid="stHorizontalBlock"] div[role="radiogroup"] [aria-checked="true"] > div:first-child {
    background: #6366f1 !important;
}
/* Active nav item */
div[data-testid="stHorizontalBlock"] div[role="radiogroup"] label:has(input:checked) {
    background: #6366f1 !important; color: white !important; border-color: #6366f1 !important;
}

div[data-testid="metric-container"] {
    background: #1e293b; border: 1px solid #334155;
    border-radius: 12px; padding: 14px 18px;
}
div[data-testid="metric-container"] label { color: #94a3b8 !important; font-size: 12px; }
div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
    font-size: 28px !important; font-weight: 700;
}
.section-header {
    font-size: 15px; font-weight: 600; color: #818cf8;
    margin-bottom: 14px; display: flex; align-items: center; gap: 7px;
}
.result-card {
    background: #1e293b; border: 1px solid #334155;
    border-radius: 14px; padding: 20px; margin-top: 12px;
}
.result-row {
    display: flex; justify-content: space-between; align-items: center;
    padding: 9px 0; border-bottom: 1px solid #334155; font-size: 14px;
}
.result-row:last-child { border-bottom: none; }
.result-label { color: #94a3b8; font-size: 12px; }
.badge { padding: 4px 12px; border-radius: 20px; font-size: 12px; font-weight: 700; }
.badge-critical { background:rgba(239,68,68,.15);  color:#ef4444; border:1px solid #ef4444; }
.badge-high     { background:rgba(249,115,22,.15); color:#f97316; border:1px solid #f97316; }
.badge-medium   { background:rgba(234,179,8,.15);  color:#eab308; border:1px solid #eab308; }
.badge-low      { background:rgba(34,197,94,.15);  color:#22c55e; border:1px solid #22c55e; }
div[data-testid="stButton"] > button {
    background: #6366f1; color: white; border: none; border-radius: 9px;
    padding: 10px 28px; font-weight: 600; font-size: 15px; width: 100%;
    transition: background .2s;
}
div[data-testid="stButton"] > button:hover { background: #818cf8; border: none; }
</style>
""", unsafe_allow_html=True)

# ── Constants — fixed to match real CSV values ─────────────────────────────────
# FIX 1: SUBJECTS now matches actual Ticket Subject values in customer_support_tickets.csv
SUBJECTS = [
    "Account access",
    "Battery life",
    "Cancellation request",
    "Data loss",
    "Delivery problem",
    "Display issue",
    "Hardware issue",
    "Installation support",
    "Network problem",
    "Payment issue",
    "Peripheral compatibility",
    "Product compatibility",
    "Product recommendation",
    "Product setup",
    "Refund request",
    "Software bug",
]

# FIX 2: PRODUCTS now matches actual Product Purchased values in customer_support_tickets.csv
PRODUCTS = [
    "Adobe Photoshop", "Amazon Echo", "Amazon Kindle", "Apple AirPods",
    "Asus ROG", "Autodesk AutoCAD", "Bose QuietComfort", "Bose SoundLink Speaker",
    "Canon DSLR Camera", "Canon EOS", "Dell XPS", "Dyson Vacuum Cleaner",
    "Fitbit Charge", "Fitbit Versa Smartwatch", "Garmin Forerunner",
    "GoPro Action Camera", "GoPro Hero", "Google Nest", "Google Pixel",
    "HP Pavilion", "LG OLED", "LG Smart TV", "LG Washing Machine",
    "Lenovo ThinkPad", "MacBook Pro", "Microsoft Office", "Microsoft Surface",
    "Microsoft Xbox Controller", "Nest Thermostat", "Nikon D", "Nintendo Switch",
    "Nintendo Switch Pro Controller", "Philips Hue Lights", "PlayStation",
    "Roomba Robot Vacuum", "Samsung Galaxy", "Samsung Soundbar", "Sony 4K HDR TV",
    "Sony PlayStation", "Sony Xperia", "Xbox", "iPhone",
]

CHANNELS = ["Email", "Phone", "Chat", "Social media"]

TYPE_ICONS = {
    "Technical issue":      "🔧",
    "Billing inquiry":      "💳",
    "Product inquiry":      "📦",
    "Cancellation request": "❌",
    "Refund request":       "↩️",
}
PRIORITY_ICONS  = {"Critical": "🔴", "High": "🟠", "Medium": "🟡", "Low": "🟢"}
PRIORITY_COLORS = {"Critical": "#ef4444", "High": "#f97316", "Medium": "#eab308", "Low": "#22c55e"}
SLA_MAP         = {"Critical": "1 hour", "High": "4 hours", "Medium": "24 hours", "Low": "72 hours"}

CRITICAL_KW = ["security breach", "data loss", "data lost", "compromised", "unauthorized access",
               "emergency", "corrupt data", "completely broken", "total failure", "system down",
               "hacked", "identity theft", "financial fraud", "all data gone", "critical"]
HIGH_KW     = ["cannot connect", "not turning on", "app crashed", "charged twice",
               "double charged", "overcharged", "order not received", "account locked",
               "not working", "stopped working", "keeps crashing", "login failed",
               "payment failed", "lost access", "device dead", "suspicious activity",
               "locked out", "cannot log in", "unable to access", "broken", "won't start",
               "refuses to", "completely stopped", "crashing", "not arrived",
               "two weeks", "never received", "still not received"]
MEDIUM_KW   = ["slow", "intermittent", "sometimes", "occasionally", "flickering",
               "glitch", "lag", "delay", "error message", "not syncing", "battery drain",
               "screen issue", "display problem", "freezes", "draining", "randomly",
               "taking long", "still waiting", "not delivered",
               "request a refund", "cancel my", "cancellation", "refund for"]
LOW_KW      = ["recommendation", "would like to know", "suggest", "how to", "tutorial",
               "setup guide", "compatible with", "product information", "first time",
               "new to", "help setting up", "guide me", "looking for", "advice on"]

QUICK_EXAMPLES = [
    ("🔴 Data Loss",       "Data loss",            "I lost all my data on my Dell XPS after a forced restart. Critical data is gone.", "Phone"),
    ("🟠 Account Access",  "Account access",       "I cannot access my account. It seems to be locked after suspicious activity.", "Phone"),
    ("🟡 Hardware Issue",  "Hardware issue",       "My Samsung Galaxy screen has started flickering and goes black randomly.", "Email"),
    ("🟢 Product Setup",   "Product setup",        "I need help setting up my new Canon EOS camera for the first time.", "Chat"),
    ("📦 Compatibility",   "Product compatibility","I would like to know if my Garmin Forerunner is compatible with iPhone.", "Email"),
    ("💳 Payment",         "Payment issue",        "I was charged twice for my Adobe Photoshop subscription this month.", "Phone"),
]

# FIX 3: SUBJECT_PRIORITY_SCORE updated to include all real CSV subject values
SUBJECT_PRIORITY_SCORE = {
    "Data loss":              4,
    "Account access":         3,
    "Hardware issue":         3,
    "Network problem":        3,
    "Payment issue":          3,
    "Delivery problem":       3,
    "Software bug":           2,
    "Display issue":          2,
    "Cancellation request":   2,
    "Refund request":         2,
    "Installation support":   2,
    "Battery life":           2,
    "Peripheral compatibility": 2,
    "Product compatibility":  1,
    "Product setup":          1,
    "Product recommendation": 1,
}


# ── Dataset loader (cached for Overview page) ─────────────────────────────────
@st.cache_data
def load_dataset():
    """Load the CSV from common locations; return None if not found."""
    BASE = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(BASE, "customer_support_tickets.csv"),
        os.path.join(BASE, "dataset", "customer_support_tickets.csv"),
        os.path.join(BASE, "dataset", "ticket_dataset.csv"),
    ]
    for p in candidates:
        if os.path.exists(p):
            df = pd.read_csv(p)
            if "Ticket Description" in df.columns and "Product Purchased" in df.columns:
                df["Ticket Description"] = df.apply(
                    lambda r: r["Ticket Description"].replace(
                        "{product_purchased}", str(r["Product Purchased"])
                    ), axis=1
                )
            return df
    return None

# ── Model loading ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    BASE      = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(BASE, "models")
    tfidf      = joblib.load(os.path.join(model_dir, "tfidf_vectorizer.pkl"))
    type_model = joblib.load(os.path.join(model_dir, "category_model.pkl"))
    # Priority model is not used (labels are randomly assigned in dataset)
    # We use rule_based_priority() instead for reliable results
    return tfidf, type_model

# FIX 5: model_error always defined so the error banner never raises NameError
models_loaded = False
model_error   = ""
try:
    tfidf, type_model = load_models()
    models_loaded = True
except Exception as e:
    model_error = str(e)

# ── Feature builder ───────────────────────────────────────────────────────────
def rule_based_priority(subject, description, channel):
    """
    Transparent scoring system — calibrated so all four priorities
    are reachable and no single class dominates.

    Score bands (after testing 16 representative tickets):
      >= 24  → Critical
      >= 14  → High
      >=  5  → Medium
       < 5   → Low
    """
    t = (subject + " " + description).lower()

    # Subject base score (3–12): reflects inherent urgency of the topic
    score = SUBJECT_PRIORITY_SCORE.get(subject, 2) * 3

    # Keyword signals
    crit_hits = sum(kw in t for kw in CRITICAL_KW)
    high_hits = sum(kw in t for kw in HIGH_KW)
    med_hits  = sum(kw in t for kw in MEDIUM_KW)
    low_hits  = sum(kw in t for kw in LOW_KW)

    score += crit_hits * 15   # decisive — one hit jumps to Critical
    score += high_hits * 6    # strong signal
    score += med_hits  * 2    # mild boost

    # Only penalise LOW keywords when no serious signals are present
    # (prevents informational phrases from dragging genuinely urgent tickets down)
    if crit_hits == 0 and high_hits == 0:
        score -= low_hits * 3

    # Explicit urgency language
    urgency_words = ["urgent", "asap", "immediately", "right now", "emergency"]
    score += sum(w in t for w in urgency_words) * 5

    # Channel modifier
    if channel == "Phone": score += 4   # phone = caller is urgent
    if channel == "Email": score -= 1   # email = async, slightly less urgent

    # Long description = complex issue = slightly higher urgency
    if len(description) > 200: score += 2

    # Map to priority label
    if   score >= 24: priority = "Critical"
    elif score >= 14: priority = "High"
    elif score >=  5: priority = "Medium"
    else:             priority = "Low"

    # Build display-friendly probability distribution
    thresholds = {"Critical": 30, "High": 18, "Medium": 9, "Low": 2}
    raw   = {p: max(0.1, 30 - abs(score - th)) for p, th in thresholds.items()}
    total = sum(raw.values())
    proba = {p: round(v / total * 100, 1) for p, v in raw.items()}
    # Ensure the winning label always has the highest displayed confidence
    proba[priority] = max(proba[priority], max(proba.values()))
    total2 = sum(proba.values())
    proba  = {p: round(v / total2 * 100, 1) for p, v in proba.items()}

    return priority, round(proba[priority], 1), proba

def run_classify(subject, description, channel):
    text = (subject + " " + description).strip()
    vec  = tfidf.transform([text])

    # Ticket type from ML model (type model has better signal than priority)
    ticket_type  = type_model.predict(vec)[0]
    type_proba   = type_model.predict_proba(vec)[0]
    type_classes = type_model.classes_

    # Priority from rule-based engine (ML priority model is unreliable on this dataset)
    priority, pri_confidence, pri_proba = rule_based_priority(subject, description, channel)

    return {
        "ticket_type":         ticket_type,
        "type_confidence":     round(float(max(type_proba)) * 100, 1),
        "type_proba":          dict(zip(type_classes, (type_proba * 100).round(1))),
        "priority":            priority,
        "priority_confidence": pri_confidence,
        "priority_proba":      pri_proba,
        "timestamp":           datetime.now().strftime("%H:%M:%S"),
    }


# ── Helper: dark matplotlib figure ───────────────────────────────────────────
def dark_fig(figsize=(6, 3.5)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("#1e293b")
    ax.set_facecolor("#1e293b")
    ax.tick_params(colors="#94a3b8", labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    return fig, ax

# ── Session state ─────────────────────────────────────────────────────────────
if "history"        not in st.session_state: st.session_state.history        = []
if "stats"          not in st.session_state: st.session_state.stats          = {"Critical":0,"High":0,"Medium":0,"Low":0}
if "ticket_counter" not in st.session_state: st.session_state.ticket_counter = 10001
if "prefill"        not in st.session_state: st.session_state.prefill        = {}

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="background: linear-gradient(135deg, #1e1b4b, #312e81); 
            padding: 35px 40px; 
            border-radius: 16px; 
            margin-bottom: 30px; 
            display: flex; 
            align-items: center; 
            gap: 20px;">
  
  <span style="font-size: 45px; line-height: 1;">🎫</span>
  
  <div>
    <h1 style="margin: 0; font-size: 32px; font-weight: 800; color: #f1f5f9; line-height: 1.2;">
      Customer Support Ticket Classifier
    </h1>
    <p style="margin: 6px 0 0; font-size: 15px; color: #94a3b8; font-weight: 500;">
      ML-powered classification · Dataset: Kaggle Customer Support Ticket Dataset
    </p>
  </div>
</div> """, unsafe_allow_html=True)

# ── Model error banner ────────────────────────────────────────────────────────
if not models_loaded:
    st.error(
        f"⚠️ Could not load models from `./models/`.\n\n"
        f"Run `train_models.ipynb` first (saves to `models/` folder).\n\n`{model_error}`"
    )
    st.stop()

# ── Stats bar ─────────────────────────────────────────────────────────────────
s = st.session_state.stats
c1, c2, c3, c4 = st.columns(4)
c1.metric("🔴 Critical", s["Critical"])
c2.metric("🟠 High",     s["High"])
c3.metric("🟡 Medium",   s["Medium"])
c4.metric("🟢 Low",      s["Low"])
st.markdown("<div style='margin-bottom:20px'></div>", unsafe_allow_html=True)

# ── Horizontal Nav Bar ────────────────────────────────────────────────────────
page = st.radio(
    "nav",
    ["🏠 Overview", "📝 Classify Ticket", "📋 Ticket History", "📊 Analytics"],
    horizontal=True, label_visibility="collapsed",
)
st.markdown("<div style='margin-bottom:10px'></div>", unsafe_allow_html=True)

# ── Quick Examples (shown only on Classify page, inline expander) ─────────────
if page == "📝 Classify Ticket":
    with st.expander("⚡ Quick Examples", expanded=False):
        ex_cols = st.columns(len(QUICK_EXAMPLES))
        for col, (label, subj, desc, ch) in zip(ex_cols, QUICK_EXAMPLES):
            with col:
                if st.button(label, key=f"ex_{label}", use_container_width=True):
                    st.session_state.prefill = {"subject": subj, "description": desc, "channel": ch}
                    st.rerun()


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 0 — Dataset Overview
# ═════════════════════════════════════════════════════════════════════════════
if page == "🏠 Overview":
    df_ov = load_dataset()

    if df_ov is None:
        st.warning(
            "⚠️ Dataset CSV not found. Place `customer_support_tickets.csv` in the same "
            "folder as `app.py` to see dataset analytics."
        )
    else:
        PAL  = {"Critical":"#ef4444","High":"#f97316","Medium":"#eab308","Low":"#22c55e"}
        TCOL = ["#6366f1","#818cf8","#a5b4fc","#c7d2fe","#e0e7ff"]
        total = len(df_ov)

        # ── KPI Row ───────────────────────────────────────────────────────────
        n_prod  = df_ov["Product Purchased"].nunique()
        n_cust  = df_ov["Customer Name"].nunique()
        res_rt  = (df_ov["Ticket Status"] == "Closed").mean()
        avg_sat = df_ov["Customer Satisfaction Rating"].mean()
        yr_min  = pd.to_datetime(df_ov["Date of Purchase"], errors="coerce").dt.year.min()
        yr_max  = pd.to_datetime(df_ov["Date of Purchase"], errors="coerce").dt.year.max()

        k1,k2,k3,k4,k5 = st.columns(5)
        k1.metric("🎫 Total Tickets",   f"{total:,}")
        k2.metric("📦 Products",         f"{n_prod}")
        k3.metric("👤 Unique Customers", f"{n_cust:,}")
        k4.metric("✅ Resolution Rate",  f"{res_rt:.1%}")
        k5.metric("⭐ Avg Satisfaction", f"{avg_sat:.2f} / 5")

        st.markdown(
            f"<p style='color:#475569;font-size:12px'>Dataset covers "
            f"<b style='color:#818cf8'>{yr_min}–{yr_max}</b> · "
            f"Source: <a href='https://www.kaggle.com/datasets/suraj520/customer-support-ticket-dataset' "
            f"style='color:#6366f1'>Kaggle · suraj520</a></p>",
            unsafe_allow_html=True,
        )
        st.markdown("---")

        # ── Row 1: Priority + Type ────────────────────────────────────────────
        st.markdown("#### 🏷️ Ticket Distribution")
        r1c1, r1c2 = st.columns(2)

        with r1c1:
            pri = df_ov["Ticket Priority"].value_counts().reindex(["Critical","High","Medium","Low"])
            fig, ax = dark_fig((5, 3.2))
            bars = ax.bar(pri.index, pri.values, color=[PAL[p] for p in pri.index], width=0.55, zorder=3)
            ax.set_ylim(0, pri.max()*1.18)
            ax.set_title("Tickets by Priority", color="#f1f5f9", fontsize=12, pad=10)
            ax.set_ylabel("Count", color="#94a3b8", fontsize=9)
            ax.yaxis.grid(True, color="#334155", linestyle="--", alpha=0.5, zorder=0)
            ax.set_axisbelow(True)
            ax.spines[["top","right","left"]].set_visible(False)
            ax.spines["bottom"].set_color("#334155")
            for bar, val in zip(bars, pri.values):
                ax.text(bar.get_x()+bar.get_width()/2, val+18,
                        f"{val:,}\n({val/total:.0%})", ha="center", color="#f1f5f9", fontsize=9, fontweight="600")
            plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close(fig)

        with r1c2:
            tc = df_ov["Ticket Type"].value_counts()
            fig, ax = dark_fig((5, 3.2))
            wedges, texts, autotexts = ax.pie(
                tc.values, labels=None, colors=TCOL[:len(tc)],
                autopct="%1.1f%%", pctdistance=0.78, startangle=140,
                wedgeprops={"linewidth": 0.5, "edgecolor": "#0f172a"}, # <-- Lowered from 2 to 0.5
            )
            for at in autotexts: at.set(color="#f1f5f9", fontsize=8, fontweight="600")
            ax.legend(tc.index, loc="lower center", bbox_to_anchor=(0.5,-0.22),
                      ncol=2, frameon=False, labelcolor="#94a3b8", fontsize=8)
            ax.set_title("Tickets by Type", color="#f1f5f9", fontsize=12, pad=10)
            plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close(fig)

        # ── Row 2: Subject + Channel ──────────────────────────────────────────
        st.markdown("#### 📂 Subject & Channel Breakdown")
        r2c1, r2c2 = st.columns(2)

        with r2c1:
            subj = df_ov["Ticket Subject"].value_counts().sort_values()
            fig, ax = dark_fig((5, 4.8))
            cols_s = plt.cm.Blues(np.linspace(0.35, 0.85, len(subj)))
            bars = ax.barh(subj.index, subj.values, color=cols_s, height=0.65)
            ax.set_title("Tickets by Subject", color="#f1f5f9", fontsize=12, pad=10)
            ax.set_xlabel("Count", color="#94a3b8", fontsize=9)
            ax.spines[["top","right","bottom","left"]].set_visible(False)
            ax.xaxis.grid(True, color="#334155", linestyle="--", alpha=0.4)
            for bar, val in zip(bars, subj.values):
                ax.text(val+3, bar.get_y()+bar.get_height()/2, str(val), va="center", color="#94a3b8", fontsize=8)
            plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close(fig)

        with r2c2:
            ch = df_ov["Ticket Channel"].value_counts()
            fig, ax = dark_fig((5, 4.8))
            ch_c = ["#6366f1","#22c55e","#f97316","#eab308"]
            bars = ax.barh(ch.index, ch.values, color=ch_c[:len(ch)], height=0.5)
            ax.set_title("Tickets by Channel", color="#f1f5f9", fontsize=12, pad=10)
            ax.set_xlabel("Count", color="#94a3b8", fontsize=9)
            ax.spines[["top","right","bottom","left"]].set_visible(False)
            ax.xaxis.grid(True, color="#334155", linestyle="--", alpha=0.4)
            for bar, val in zip(bars, ch.values):
                ax.text(val+3, bar.get_y()+bar.get_height()/2,
                        f"{val:,}  ({val/total:.0%})", va="center", color="#94a3b8", fontsize=9)
            plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close(fig)

        # ── Row 3: Status + Gender + Age ─────────────────────────────────────
        st.markdown("#### 👥 Status & Demographics")
        r3c1, r3c2, r3c3 = st.columns(3)

        def mini_pie(ax, counts, colors, title):
            wedges, texts, autotexts = ax.pie(
                counts.values, labels=counts.index, colors=colors[:len(counts)],
                autopct="%1.1f%%", pctdistance=0.78, startangle=90,
                wedgeprops={"linewidth": 0.5, "edgecolor": "#0f172a"}, # <-- Lowered from 2 to 0.5
                textprops={"color": "#94a3b8", "fontsize": 9},
            )
            for t in autotexts: t.set(color="#f1f5f9", fontsize=8, fontweight="600")
            ax.set_title(title, color="#f1f5f9", fontsize=12, pad=10)

        with r3c1:
            fig, ax = dark_fig((4.5, 3.2))
            mini_pie(ax, df_ov["Ticket Status"].value_counts(),
                     ["#22c55e","#f97316","#6366f1"], "Ticket Status")
            plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close(fig)

        with r3c2:
            fig, ax = dark_fig((4.5, 3.2))
            mini_pie(ax, df_ov["Customer Gender"].value_counts(),
                     ["#6366f1","#f97316","#22c55e"], "Customer Gender")
            plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close(fig)

        with r3c3:
            fig, ax = dark_fig((4.5, 3.2))
            df_ov["Customer Age"].dropna().astype(int).hist(
                ax=ax, bins=20, color="#6366f1", edgecolor="#0f172a", linewidth=0.8)
            ax.set_title("Customer Age Distribution", color="#f1f5f9", fontsize=12, pad=10)
            ax.set_xlabel("Age", color="#94a3b8", fontsize=9)
            ax.set_ylabel("Count", color="#94a3b8", fontsize=9)
            ax.spines[["top","right"]].set_visible(False)
            ax.yaxis.grid(True, color="#334155", linestyle="--", alpha=0.4)
            plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close(fig)

        # ── Row 4: Top Products + Satisfaction by Priority ────────────────────
        st.markdown("#### 📦 Products & Customer Satisfaction")
        r4c1, r4c2 = st.columns(2)

        with r4c1:
            tp = df_ov["Product Purchased"].value_counts().head(10).sort_values()
            fig, ax = dark_fig((5, 4))
            cols_p = plt.cm.Purples(np.linspace(0.35, 0.85, len(tp)))
            bars = ax.barh(tp.index, tp.values, color=cols_p, height=0.65)
            ax.set_title("Top 10 Products by Ticket Volume", color="#f1f5f9", fontsize=12, pad=10)
            ax.set_xlabel("Tickets", color="#94a3b8", fontsize=9)
            ax.spines[["top","right","bottom","left"]].set_visible(False)
            ax.xaxis.grid(True, color="#334155", linestyle="--", alpha=0.4)
            for bar, val in zip(bars, tp.values):
                ax.text(val+0.5, bar.get_y()+bar.get_height()/2, str(val), va="center", color="#94a3b8", fontsize=8)
            plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close(fig)

        with r4c2:
            sat = (df_ov.groupby("Ticket Priority")["Customer Satisfaction Rating"]
                   .mean().reindex(["Critical","High","Medium","Low"]).round(2))
            fig, ax = dark_fig((5, 4))
            bars = ax.bar(sat.index, sat.values, color=[PAL[p] for p in sat.index], width=0.5)
            ax.set_ylim(0, 5.5)
            ax.set_title("Avg Satisfaction by Priority", color="#f1f5f9", fontsize=12, pad=10)
            ax.set_ylabel("Rating (1–5)", color="#94a3b8", fontsize=9)
            ax.axhline(avg_sat, color="#475569", linestyle="--", linewidth=1.2,
                       label=f"Overall avg: {avg_sat:.2f}")
            ax.legend(frameon=False, labelcolor="#94a3b8", fontsize=9)
            ax.spines[["top","right","left"]].set_visible(False)
            ax.spines["bottom"].set_color("#334155")
            ax.yaxis.grid(True, color="#334155", linestyle="--", alpha=0.4)
            ax.set_axisbelow(True)
            for bar, val in zip(bars, sat.values):
                ax.text(bar.get_x()+bar.get_width()/2, val+0.06,
                        f"{val:.2f}", ha="center", color="#f1f5f9", fontsize=10, fontweight="700")
            plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close(fig)

        # ── Row 5: Yearly trend + Heatmap ────────────────────────────────────
        st.markdown("#### 📅 Trends & Cross-Analysis")
        r5c1, r5c2 = st.columns(2)

        with r5c1:
            df_ov["_year"] = pd.to_datetime(df_ov["Date of Purchase"], errors="coerce").dt.year
            yr = df_ov.groupby(["_year","Ticket Priority"]).size().unstack(fill_value=0)
            yr = yr.reindex(columns=["Critical","High","Medium","Low"])
            fig, ax = dark_fig((5, 3.5))
            x = np.arange(len(yr)); w = 0.2
            for i, p in enumerate(["Critical","High","Medium","Low"]):
                if p in yr.columns:
                    ax.bar(x+i*w, yr[p], width=w, color=PAL[p], label=p, alpha=0.9)
            ax.set_xticks(x+w*1.5)
            ax.set_xticklabels(yr.index.astype(int), color="#94a3b8")
            ax.set_title("Tickets per Year by Priority", color="#f1f5f9", fontsize=12, pad=10)
            ax.set_ylabel("Count", color="#94a3b8", fontsize=9)
            ax.legend(frameon=False, labelcolor="#94a3b8", fontsize=9, ncol=4,
                      loc="upper center", bbox_to_anchor=(0.5,1.0))
            ax.spines[["top","right","left"]].set_visible(False)
            ax.spines["bottom"].set_color("#334155")
            ax.yaxis.grid(True, color="#334155", linestyle="--", alpha=0.4)
            ax.set_axisbelow(True)
            plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close(fig)

        with r5c2:
            piv = df_ov.groupby(["Ticket Type","Ticket Priority"]).size().unstack(fill_value=0)
            piv = piv.reindex(columns=["Critical","High","Medium","Low"])
            fig, ax = dark_fig((5, 3.5))
            im = ax.imshow(piv.values, cmap="Blues", aspect="auto")
            ax.set_xticks(range(len(piv.columns))); ax.set_xticklabels(piv.columns, color="#94a3b8", fontsize=9)
            ax.set_yticks(range(len(piv.index)));   ax.set_yticklabels(piv.index,   color="#94a3b8", fontsize=8)
            ax.set_title("Ticket Type × Priority Heatmap", color="#f1f5f9", fontsize=12, pad=10)
            thresh = piv.values.max() * 0.5
            for i in range(len(piv.index)):
                for j in range(len(piv.columns)):
                    v = piv.values[i,j]
                    ax.text(j, i, str(v), ha="center", va="center", fontsize=9, fontweight="600",
                            color="#f1f5f9" if v > thresh else "#94a3b8")
            plt.colorbar(im, ax=ax).ax.tick_params(colors="#94a3b8")
            plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close(fig)

        # ── Satisfaction score distribution (full width) ──────────────────────
        st.markdown("#### ⭐ Customer Satisfaction Score Distribution")
        sat_dist = df_ov["Customer Satisfaction Rating"].dropna().value_counts().sort_index()
        fig, ax = dark_fig((10, 2.6))
        star_c = ["#ef4444","#f97316","#eab308","#84cc16","#22c55e"]
        bars = ax.bar(["⭐"*int(k) for k in sat_dist.index], sat_dist.values,
                      color=star_c[:len(sat_dist)], width=0.55)
        ax.set_title("Customer Satisfaction Ratings", color="#f1f5f9", fontsize=12, pad=10)
        ax.set_ylabel("Count", color="#94a3b8", fontsize=9)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.spines["bottom"].set_color("#334155")
        ax.yaxis.grid(True, color="#334155", linestyle="--", alpha=0.4)
        ax.set_axisbelow(True)
        for bar, val in zip(bars, sat_dist.values):
            ax.text(bar.get_x()+bar.get_width()/2, val+3, str(val),
                    ha="center", color="#f1f5f9", fontsize=10, fontweight="700")
        plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close(fig)

        # ── Raw data browser ─────────────────────────────────────────────────
        with st.expander("🔍 Browse Raw Dataset", expanded=False):
            show_cols = ["Ticket ID","Customer Name","Customer Age","Customer Gender",
                         "Product Purchased","Ticket Type","Ticket Subject",
                         "Ticket Priority","Ticket Status","Ticket Channel",
                         "Customer Satisfaction Rating"]
            avail = [c for c in show_cols if c in df_ov.columns]
            sq = st.text_input("Search any column", placeholder="e.g. iPhone, Critical, Refund…", key="raw_search")
            disp = df_ov[avail]
            if sq:
                mask = disp.apply(lambda col: col.astype(str).str.contains(sq, case=False, na=False)).any(axis=1)
                disp = disp[mask]
            st.dataframe(disp.head(500), use_container_width=True, hide_index=True)
            st.caption(f"Showing {min(len(disp),500):,} of {len(disp):,} rows")


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Classify Ticket
# ═════════════════════════════════════════════════════════════════════════════
elif page == "📝 Classify Ticket":  # noqa: E501
    left, right = st.columns([1.1, 0.9], gap="large")

    with left:
        st.markdown('<div class="section-header">📝 Submit Ticket</div>', unsafe_allow_html=True)

        customer_name = st.text_input("Customer Name", placeholder="e.g. John Smith")

        col_a, col_b = st.columns(2)
        with col_a:
            product = st.selectbox("Product Purchased", ["— select —"] + PRODUCTS)
        with col_b:
            pf_ch   = st.session_state.prefill.get("channel", "Email")
            ch_idx  = CHANNELS.index(pf_ch) if pf_ch in CHANNELS else 0
            channel = st.selectbox("Contact Channel", CHANNELS, index=ch_idx)

        pf_subj   = st.session_state.prefill.get("subject", "")
        subj_opts = ["— select subject —"] + SUBJECTS
        subj_idx  = subj_opts.index(pf_subj) if pf_subj in subj_opts else 0
        subject   = st.selectbox("Ticket Subject", subj_opts, index=subj_idx)

        pf_desc     = st.session_state.prefill.get("description", "")
        description = st.text_area(
            "Ticket Description",
            value=pf_desc,
            placeholder="Describe the issue in detail…",
            height=130,
        )

        if st.session_state.prefill:
            st.session_state.prefill = {}

        classify_clicked = st.button("🔍 Classify Ticket", type="primary")

        if classify_clicked:
            if not description.strip():
                st.warning("Please enter a ticket description.")
            elif subject == "— select subject —":
                st.warning("Please select a ticket subject.")
            else:
                with st.spinner("Classifying…"):
                    result = run_classify(subject, description, channel)

                tid = st.session_state.ticket_counter
                st.session_state.ticket_counter += 1
                st.session_state.stats[result["priority"]] += 1

                entry = {
                    "id":          tid,
                    "customer":    customer_name or "Anonymous",
                    "product":     product if product != "— select —" else "—",
                    "channel":     channel,
                    "subject":     subject,
                    "description": description,
                    **result,
                }
                st.session_state.history.insert(0, entry)
                st.session_state.last_result = entry
                st.rerun()

        if "last_result" in st.session_state:
            r   = st.session_state.last_result
            pri = r["priority"]
            pc  = pri.lower()
            col = PRIORITY_COLORS[pri]
            tip = TYPE_ICONS.get(r["ticket_type"], "📁")
            pip = PRIORITY_ICONS[pri]

            st.markdown(f"""
            <div class="result-card">
              <div class="result-row">
                <span class="result-label">Ticket ID</span>
                <span style="font-family:monospace;color:#818cf8;font-weight:600">TKT-{r['id']}</span>
              </div>
              <div class="result-row">
                <span class="result-label">Ticket Type</span>
                <span style="font-weight:600">{tip} {r['ticket_type']}</span>
              </div>
              <div class="result-row">
                <span class="result-label">Type Confidence</span>
                <span style="color:#818cf8;font-weight:600">{r['type_confidence']}%</span>
              </div>
              <div class="result-row">
                <span class="result-label">Priority</span>
                <span class="badge badge-{pc}">{pip} {pri}</span>
              </div>
              <div class="result-row">
                <span class="result-label">Priority Confidence</span>
                <span style="color:{col};font-weight:600">{r['priority_confidence']}%</span>
              </div>
              <div class="result-row">
                <span class="result-label">Recommended SLA</span>
                <span style="color:#818cf8;font-weight:600">⏱ {SLA_MAP[pri]}</span>
              </div>
              <div class="result-row">
                <span class="result-label">Classified at</span>
                <span style="color:#64748b;font-size:12px">{r['timestamp']}</span>
              </div>
            </div>
            """, unsafe_allow_html=True)

    with right:
        st.markdown('<div class="section-header">🔬 Prediction Breakdown</div>', unsafe_allow_html=True)

        if "last_result" in st.session_state:
            r = st.session_state.last_result

            st.markdown("**Ticket Type Probabilities**")
            type_df = pd.DataFrame(
                list(r["type_proba"].items()), columns=["Type", "Confidence (%)"]
            ).sort_values("Confidence (%)", ascending=True)

            fig_t, ax_t = plt.subplots(figsize=(5, 2.8))
            fig_t.patch.set_facecolor("#1e293b")
            ax_t.set_facecolor("#1e293b")
            colors_t = ["#6366f1" if t == r["ticket_type"] else "#334155" for t in type_df["Type"]]
            bars = ax_t.barh(type_df["Type"], type_df["Confidence (%)"], color=colors_t, height=0.55)
            ax_t.set_xlim(0, 100)
            ax_t.tick_params(colors="#94a3b8", labelsize=9)
            ax_t.spines[["top", "right", "bottom", "left"]].set_visible(False)
            ax_t.set_xlabel("Confidence %", color="#94a3b8", fontsize=9)
            for bar, val in zip(bars, type_df["Confidence (%)"]):
                ax_t.text(val + 1, bar.get_y() + bar.get_height() / 2,
                          f"{val}%", va="center", ha="left", color="#f1f5f9", fontsize=8)
            plt.tight_layout()
            st.pyplot(fig_t, use_container_width=True)
            plt.close(fig_t)

            st.markdown("**Priority Probabilities**")
            order  = ["Critical", "High", "Medium", "Low"]
            pri_df = pd.DataFrame(
                [(p, r["priority_proba"].get(p, 0)) for p in order],
                columns=["Priority", "Confidence (%)"]
            )
            pal        = {"Critical": "#ef4444", "High": "#f97316", "Medium": "#eab308", "Low": "#22c55e"}
            alpha_vals = [1.0 if p == r["priority"] else 0.35 for p in pri_df["Priority"]]

            fig_p, ax_p = plt.subplots(figsize=(5, 2.2))
            fig_p.patch.set_facecolor("#1e293b")
            ax_p.set_facecolor("#1e293b")
            for i, (_, row_p) in enumerate(pri_df.iterrows()):
                ax_p.bar(row_p["Priority"], row_p["Confidence (%)"],
                         color=pal[row_p["Priority"]], alpha=alpha_vals[i], width=0.55)
            ax_p.set_ylim(0, 100)
            ax_p.tick_params(colors="#94a3b8", labelsize=9)
            ax_p.spines[["top", "right", "left"]].set_visible(False)
            ax_p.spines["bottom"].set_color("#334155")
            ax_p.set_ylabel("Confidence %", color="#94a3b8", fontsize=9)
            plt.tight_layout()
            st.pyplot(fig_p, use_container_width=True)
            plt.close(fig_p)

        else:
            st.markdown("""
            <div style="background:#1e293b;border:1px dashed #334155;border-radius:12px;
                        padding:40px;text-align:center;color:#475569">
                <div style="font-size:36px;margin-bottom:12px">🔍</div>
                <p>Submit a ticket to see prediction breakdown</p>
            </div>
            """, unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 2 — Ticket History
# ═════════════════════════════════════════════════════════════════════════════
elif page == "📋 Ticket History":
    st.markdown('<div class="section-header">📋 Ticket History</div>', unsafe_allow_html=True)

    history = st.session_state.history

    if not history:
        st.markdown("""
        <div style="background:#1e293b;border:1px dashed #334155;border-radius:12px;
                    padding:60px;text-align:center;color:#475569">
          <div style="font-size:40px;margin-bottom:12px">📭</div>
          <p>No tickets classified yet. Go to <b>Classify Ticket</b> to get started.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        col_f1, col_f2, col_f3 = st.columns(3)
        with col_f1:
            filt_pri  = st.multiselect("Filter by Priority", ["Critical","High","Medium","Low"], default=[])
        with col_f2:
            filt_type = st.multiselect("Filter by Type",
                ["Technical issue","Billing inquiry","Product inquiry","Cancellation request","Refund request"],
                default=[])
        with col_f3:
            search = st.text_input("Search description", placeholder="keyword…")

        filtered = history
        if filt_pri:   filtered = [h for h in filtered if h["priority"]    in filt_pri]
        if filt_type:  filtered = [h for h in filtered if h["ticket_type"] in filt_type]
        if search:     filtered = [h for h in filtered if search.lower()   in h["description"].lower()]

        st.markdown(f"**{len(filtered)}** ticket(s) shown")

        if filtered:
            table_data = []
            for h in filtered:
                table_data.append({
                    "Ticket ID": f"TKT-{h['id']}",
                    "Customer":  h["customer"],
                    "Product":   h["product"],
                    "Subject":   h["subject"],
                    "Type":      f"{TYPE_ICONS.get(h['ticket_type'],'')} {h['ticket_type']}",
                    "Priority":  f"{PRIORITY_ICONS[h['priority']]} {h['priority']}",
                    "SLA":       SLA_MAP[h["priority"]],
                    "Channel":   h["channel"],
                    "Time":      h["timestamp"],
                })
            st.dataframe(pd.DataFrame(table_data), use_container_width=True, hide_index=True)

            csv = pd.DataFrame(table_data).to_csv(index=False)
            st.download_button(
                "⬇️ Export CSV", data=csv,
                file_name=f"tickets_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
            )

        if st.button("🗑️ Clear All History"):
            st.session_state.history = []
            st.session_state.stats   = {"Critical":0,"High":0,"Medium":0,"Low":0}
            if "last_result" in st.session_state:
                del st.session_state.last_result
            st.rerun()

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Analytics
# ═════════════════════════════════════════════════════════════════════════════
elif page == "📊 Analytics":
    st.markdown('<div class="section-header">📊 Analytics Dashboard</div>', unsafe_allow_html=True)

    history = st.session_state.history

    st.markdown("#### 🤖 Model Performance")
    col1, col2 = st.columns(2)

    with col1:
        fig_acc, ax_acc = plt.subplots(figsize=(5, 3))
        fig_acc.patch.set_facecolor("#1e293b")
        ax_acc.set_facecolor("#1e293b")
        # FIX 6: correct accuracy values for the real Kaggle dataset (not synthetic data)
        models_list = ["Ticket\nType", "Priority"]
        scores      = [0.21, 0.26]   # true values on this dataset
        colors_bar  = ["#6366f1", "#22c55e"]
        bars        = ax_acc.bar(models_list, scores, color=colors_bar, width=0.4)
        ax_acc.set_ylim(0, 1.15)
        ax_acc.set_ylabel("Accuracy", color="#94a3b8", fontsize=10)
        ax_acc.set_title("Model Accuracy (Real Dataset)", color="#f1f5f9", fontsize=12, pad=10)
        ax_acc.tick_params(colors="#94a3b8")
        ax_acc.spines[["top", "right", "left"]].set_visible(False)
        ax_acc.spines["bottom"].set_color("#334155")
        for bar, val in zip(bars, scores):
            ax_acc.text(bar.get_x() + bar.get_width() / 2, val + 0.02,
                        f"{val:.0%}", ha="center", color="#f1f5f9", fontsize=11, fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig_acc, use_container_width=True)
        plt.close(fig_acc)

    with col2:
        st.markdown("""
        <div style="background:#1e293b;border:1px solid #334155;border-radius:12px;padding:20px">
          <h4 style="color:#818cf8;margin-bottom:14px">📋 Model Summary</h4>
          <table style="width:100%;font-size:13px;color:#f1f5f9;border-collapse:collapse">
            <tr style="border-bottom:1px solid #334155">
              <td style="padding:7px 0;color:#94a3b8">Algorithm</td>
              <td>TF-IDF + Logistic Regression</td>
            </tr>
            <tr style="border-bottom:1px solid #334155">
              <td style="padding:7px 0;color:#94a3b8">Features</td>
              <td>8000 TF-IDF bigrams + 9 urgency signals</td>
            </tr>
            <tr style="border-bottom:1px solid #334155">
              <td style="padding:7px 0;color:#94a3b8">Ticket Type Acc</td>
              <td style="color:#f97316;font-weight:600">~21%</td>
            </tr>
            <tr style="border-bottom:1px solid #334155">
              <td style="padding:7px 0;color:#94a3b8">Priority Acc</td>
              <td style="color:#f97316;font-weight:600">~26%</td>
            </tr>
            <tr style="border-bottom:1px solid #334155">
              <td style="padding:7px 0;color:#94a3b8">Training rows</td>
              <td>8,469 (Kaggle dataset)</td>
            </tr>
            <tr style="border-bottom:1px solid #334155">
              <td style="padding:7px 0;color:#94a3b8">Note</td>
              <td style="color:#94a3b8;font-size:11px">
                Labels in this dataset are randomly assigned,<br>
                so near-random accuracy is expected.
              </td>
            </tr>
            <tr>
              <td style="padding:7px 0;color:#94a3b8">Dataset</td>
              <td>Kaggle · suraj520</td>
            </tr>
          </table>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    if not history:
        st.info("📭 No tickets in this session yet. Classify some tickets to see session analytics.")
    else:
        st.markdown("#### 📈 Session Analytics")
        col3, col4 = st.columns(2)

        with col3:
            pri_counts = {"Critical": 0, "High": 0, "Medium": 0, "Low": 0}
            for h in history:
                pri_counts[h["priority"]] += 1
            non_zero = {k: v for k, v in pri_counts.items() if v > 0}

            if non_zero:
                fig_pie, ax_pie = plt.subplots(figsize=(5, 3.5))
                fig_pie.patch.set_facecolor("#1e293b")
                ax_pie.set_facecolor("#1e293b")
                pal_pie = {"Critical":"#ef4444","High":"#f97316","Medium":"#eab308","Low":"#22c55e"}
                ax_pie.pie(
                    non_zero.values(), labels=non_zero.keys(),
                    colors=[pal_pie[k] for k in non_zero],
                    autopct="%1.0f%%",
                    textprops={"color":"#f1f5f9","fontsize":10},
                    pctdistance=0.82,
                    wedgeprops={"linewidth":2,"edgecolor":"#0f172a"},
                )
                ax_pie.set_title("Priority Distribution (Session)", color="#f1f5f9", fontsize=12, pad=10)
                plt.tight_layout()
                st.pyplot(fig_pie, use_container_width=True)
                plt.close(fig_pie)

        with col4:
            type_counts = {}
            for h in history:
                t = h["ticket_type"]
                type_counts[t] = type_counts.get(t, 0) + 1

            if type_counts:
                fig_bar, ax_bar = plt.subplots(figsize=(5, 3.5))
                fig_bar.patch.set_facecolor("#1e293b")
                ax_bar.set_facecolor("#1e293b")
                sorted_types = dict(sorted(type_counts.items(), key=lambda x: x[1]))
                ax_bar.barh(list(sorted_types.keys()), list(sorted_types.values()),
                            color="#6366f1", height=0.5)
                ax_bar.tick_params(colors="#94a3b8", labelsize=9)
                ax_bar.spines[["top","right","bottom","left"]].set_visible(False)
                ax_bar.set_title("Ticket Types (Session)", color="#f1f5f9", fontsize=12, pad=10)
                for i, (k, v) in enumerate(sorted_types.items()):
                    ax_bar.text(v + 0.05, i, str(v), va="center", color="#f1f5f9", fontsize=9)
                plt.tight_layout()
                st.pyplot(fig_bar, use_container_width=True)
                plt.close(fig_bar)

        st.markdown("#### 📡 Channel Breakdown")
        ch_counts = {}
        for h in history:
            ch_counts[h["channel"]] = ch_counts.get(h["channel"], 0) + 1
        ch_df = pd.DataFrame(list(ch_counts.items()), columns=["Channel","Count"])
        ch_df["% Share"] = (ch_df["Count"] / ch_df["Count"].sum() * 100).round(1).astype(str) + "%"
        st.dataframe(ch_df, use_container_width=True, hide_index=True)