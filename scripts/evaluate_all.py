"""Run all recommender evaluations and generate a self-contained HTML dashboard."""

import html
import json
import subprocess
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "recommenders"
VENV_PYTHON = str(ROOT / ".venv" / "bin" / "python")

MODELS = ["popularity", "similarity", "embedding", "hybrid"]
DISPLAY_NAMES = {
    "popularity": "Popularity",
    "similarity": "Similarity",
    "embedding": "Embedding",
    "hybrid": "Hybrid",
}

METRIC_LABELS = {
    "ndcg_at_k": "NDCG@25",
    "precision_at_k": "Precision@25",
    "recall_at_k": "Recall@25",
    "hits_at_k": "Hits@25",
    "coverage": "Coverage",
}


# ── Run all scripts ──────────────────────────────────────────────────────────


def run_scripts():
    scripts = []
    for model in MODELS:
        scripts.append(f"recommenders/{model}/evaluate.py")
        scripts.append(f"recommenders/{model}/recommend.py")

    for script in scripts:
        print(f"  Running {script} ...")
        result = subprocess.run(
            [VENV_PYTHON, str(ROOT / script)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            print(f"  ✗ {script} failed:\n{result.stderr}", file=sys.stderr)
            sys.exit(1)
    print()


# ── Load data ────────────────────────────────────────────────────────────────


def load_metrics():
    metrics = {}
    for model in MODELS:
        with open(DATA / model / "metrics.json") as f:
            metrics[model] = json.load(f)
    return metrics


def load_recs():
    recs = {}
    for model in MODELS:
        with open(DATA / model / "recs.json") as f:
            data = json.load(f)
        # popularity recs is a plain list; others wrap in {recommendations: [...]}
        if isinstance(data, list):
            recs[model] = data
        else:
            recs[model] = data.get("recommendations", data)
    return recs


# ── HTML generation helpers ──────────────────────────────────────────────────


def esc(text):
    return html.escape(str(text))


def fmt_metric(key, value):
    if key == "hits_at_k":
        return str(int(value))
    if key == "coverage":
        return f"{value:.1%}"
    return f"{value:.4f}"


def find_winner(metrics, key):
    """Return model name with the best value for a given metric key."""
    best_model = None
    best_val = -1
    for model in MODELS:
        val = metrics[model]["results"][key]
        if val > best_val:
            best_val = val
            best_model = model
    return best_model


def svg_bar_chart(metrics, key, label):
    """Generate an inline SVG horizontal bar chart for one metric."""
    values = {m: metrics[m]["results"][key] for m in MODELS}
    max_val = max(values.values()) if max(values.values()) > 0 else 1

    bar_h = 32
    gap = 8
    label_w = 100
    chart_w = 500
    total_w = label_w + chart_w + 80
    total_h = len(MODELS) * (bar_h + gap) + 10

    colors = {
        "popularity": "#6b7280",
        "similarity": "#3b82f6",
        "embedding": "#8b5cf6",
        "hybrid": "#10b981",
    }

    lines = [f'<svg width="{total_w}" height="{total_h}" xmlns="http://www.w3.org/2000/svg">']
    for i, model in enumerate(MODELS):
        y = i * (bar_h + gap) + 4
        val = values[model]
        bar_w = (val / max_val) * chart_w if max_val else 0
        color = colors[model]
        winner = find_winner(metrics, key)
        opacity = "1" if model == winner else "0.7"

        lines.append(
            f'  <text x="{label_w - 8}" y="{y + bar_h / 2 + 5}" '
            f'text-anchor="end" font-size="13" fill="#d1d5db" font-family="system-ui">'
            f"{esc(DISPLAY_NAMES[model])}</text>"
        )
        lines.append(
            f'  <rect x="{label_w}" y="{y}" width="{bar_w:.1f}" height="{bar_h}" '
            f'rx="4" fill="{color}" opacity="{opacity}"/>'
        )
        lines.append(
            f'  <text x="{label_w + bar_w + 8}" y="{y + bar_h / 2 + 5}" '
            f'font-size="13" fill="#9ca3af" font-family="system-ui">'
            f"{esc(fmt_metric(key, val))}</text>"
        )

    lines.append("</svg>")
    return "\n".join(lines)


# ── Dashboard HTML ───────────────────────────────────────────────────────────


def build_html(metrics, recs):
    winner = find_winner(metrics, "ndcg_at_k")
    winner_ndcg = metrics[winner]["results"]["ndcg_at_k"]

    # baseline = popularity
    baseline_ndcg = metrics["popularity"]["results"]["ndcg_at_k"]
    improvement = ((winner_ndcg - baseline_ndcg) / baseline_ndcg) * 100

    # Split info (same across models)
    split = metrics["popularity"]["split"]

    # Feature weights (hybrid only)
    feature_weights = metrics["hybrid"].get("model_info", {}).get("feature_weights", {})
    cv_auc = metrics["hybrid"].get("model_info", {}).get("cv_auc_mean")

    # Recommendation overlap
    rec_sets = {}
    for model in MODELS:
        rec_sets[model] = {r["book_id"] for r in recs[model][:25]}

    all_rec_books = {}
    for model in MODELS:
        for r in recs[model][:25]:
            bid = r["book_id"]
            if bid not in all_rec_books:
                all_rec_books[bid] = {"title": r["title"], "author": r["author"], "models": []}
            all_rec_books[bid]["models"].append(DISPLAY_NAMES[model])

    overlap_books = [
        (info["title"], info["author"], info["models"])
        for info in all_rec_books.values()
        if len(info["models"]) >= 2
    ]
    overlap_books.sort(key=lambda x: (-len(x[2]), x[0]))

    # ── Metrics table rows
    metric_keys = ["ndcg_at_k", "precision_at_k", "recall_at_k", "hits_at_k", "coverage"]
    table_rows = ""
    for key in metric_keys:
        w = find_winner(metrics, key)
        cells = ""
        for model in MODELS:
            val = metrics[model]["results"][key]
            formatted = fmt_metric(key, val)
            if model == w:
                cells += f'<td class="metric-cell winner">{esc(formatted)}</td>'
            else:
                cells += f'<td class="metric-cell">{esc(formatted)}</td>'
        table_rows += f"<tr><td class='metric-label'>{esc(METRIC_LABELS[key])}</td>{cells}</tr>\n"

    # ── Bar charts
    charts_html = ""
    for key in ["ndcg_at_k", "precision_at_k", "recall_at_k", "hits_at_k"]:
        charts_html += f"""
        <div class="chart-block">
            <h3>{esc(METRIC_LABELS[key])}</h3>
            {svg_bar_chart(metrics, key, METRIC_LABELS[key])}
        </div>"""

    # ── Feature weights chart
    fw_max = max(abs(v) for v in feature_weights.values()) if feature_weights else 1
    fw_chart_lines = []
    fw_bar_h = 28
    fw_gap = 6
    fw_label_w = 170
    fw_chart_w = 320
    fw_total_w = fw_label_w + fw_chart_w + 80
    fw_total_h = len(feature_weights) * (fw_bar_h + fw_gap) + 10
    fw_center_x = fw_label_w + fw_chart_w / 2

    fw_chart_lines.append(
        f'<svg width="{fw_total_w}" height="{fw_total_h}" xmlns="http://www.w3.org/2000/svg">'
    )
    # center line
    fw_chart_lines.append(
        f'  <line x1="{fw_center_x}" y1="0" x2="{fw_center_x}" y2="{fw_total_h}" '
        f'stroke="#374151" stroke-width="1"/>'
    )
    for i, (feat, weight) in enumerate(
        sorted(feature_weights.items(), key=lambda x: x[1], reverse=True)
    ):
        y = i * (fw_bar_h + fw_gap) + 4
        bar_w = (weight / fw_max) * (fw_chart_w / 2)
        color = "#10b981" if weight >= 0 else "#ef4444"
        x = fw_center_x if weight >= 0 else fw_center_x + bar_w

        feat_display = feat.replace("_", " ")
        fw_chart_lines.append(
            f'  <text x="{fw_label_w - 8}" y="{y + fw_bar_h / 2 + 5}" '
            f'text-anchor="end" font-size="12" fill="#d1d5db" font-family="system-ui">'
            f"{esc(feat_display)}</text>"
        )
        fw_chart_lines.append(
            f'  <rect x="{x:.1f}" y="{y}" width="{abs(bar_w):.1f}" height="{fw_bar_h}" '
            f'rx="3" fill="{color}" opacity="0.85"/>'
        )
        val_x = fw_center_x + bar_w + (8 if weight >= 0 else -8)
        anchor = "start" if weight >= 0 else "end"
        fw_chart_lines.append(
            f'  <text x="{val_x:.1f}" y="{y + fw_bar_h / 2 + 5}" '
            f'text-anchor="{anchor}" font-size="12" fill="#9ca3af" font-family="system-ui">'
            f"{weight:+.3f}</text>"
        )
    fw_chart_lines.append("</svg>")
    fw_svg = "\n".join(fw_chart_lines)

    # ── Recommendations per model
    recs_sections = ""
    for model in MODELS:
        items = ""
        for j, rec in enumerate(recs[model][:25]):
            items += (
                f'<div class="rec-item">'
                f'<span class="rec-rank">#{j + 1}</span>'
                f'<span class="rec-title">{esc(rec["title"])}</span>'
                f'<span class="rec-author">{esc(rec["author"])}</span>'
                f'<span class="rec-score">{rec["score"]:.4f}</span>'
                f"</div>\n"
            )
        model_color = {"popularity": "#6b7280", "similarity": "#3b82f6",
                       "embedding": "#8b5cf6", "hybrid": "#10b981"}[model]
        recs_sections += f"""
        <details class="rec-panel">
            <summary>
                <span class="rec-dot" style="background:{model_color}"></span>
                {esc(DISPLAY_NAMES[model])}
                <span class="rec-count">{len(recs[model][:25])} books</span>
            </summary>
            <div class="rec-list">{items}</div>
        </details>"""

    # ── Overlap section
    overlap_rows = ""
    for title, author, models in overlap_books:
        badges = "".join(
            f'<span class="badge">{esc(m)}</span>' for m in models
        )
        overlap_rows += (
            f'<tr><td class="overlap-title">{esc(title)}</td>'
            f'<td class="overlap-author">{esc(author)}</td>'
            f'<td class="overlap-models">{badges}</td></tr>\n'
        )

    cv_auc_line = ""
    if cv_auc is not None:
        cv_auc_line = f'<p class="cv-auc">5-fold CV AUC: <strong>{cv_auc:.4f}</strong></p>'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rekommend — Evaluation Dashboard</title>
<style>
*,*::before,*::after{{box-sizing:border-box}}
body{{
  margin:0;padding:0;
  font-family:system-ui,-apple-system,sans-serif;
  background:#0f172a;color:#e2e8f0;
  line-height:1.6;
}}
.container{{max-width:960px;margin:0 auto;padding:32px 24px 64px}}

/* ── Hero ── */
.hero{{
  text-align:center;padding:48px 24px 40px;
  border-bottom:1px solid #1e293b;margin-bottom:40px;
}}
.hero h1{{font-size:28px;font-weight:700;margin:0 0 8px;color:#f1f5f9;letter-spacing:-0.5px}}
.hero .subtitle{{font-size:15px;color:#94a3b8;margin:0 0 24px}}
.hero-stat{{
  display:inline-block;background:#10b981;color:#022c22;
  padding:8px 20px;border-radius:8px;font-weight:600;font-size:15px;
}}
.hero-detail{{font-size:14px;color:#64748b;margin-top:12px}}

/* ── Sections ── */
h2{{
  font-size:20px;font-weight:600;color:#f1f5f9;
  margin:40px 0 16px;padding-bottom:8px;
  border-bottom:1px solid #1e293b;
}}

/* ── Metrics table ── */
.metrics-table{{
  width:100%;border-collapse:collapse;margin-bottom:32px;
  font-size:14px;
}}
.metrics-table th{{
  text-align:center;padding:10px 16px;color:#94a3b8;font-weight:500;
  border-bottom:2px solid #1e293b;
}}
.metrics-table th:first-child{{text-align:left}}
.metric-label{{
  padding:10px 16px;font-weight:500;color:#cbd5e1;
  border-bottom:1px solid #1e293b;
}}
.metric-cell{{
  text-align:center;padding:10px 16px;color:#94a3b8;
  border-bottom:1px solid #1e293b;font-variant-numeric:tabular-nums;
}}
.metric-cell.winner{{color:#10b981;font-weight:600}}

/* ── Charts ── */
.charts-grid{{
  display:grid;grid-template-columns:1fr 1fr;gap:24px;margin-bottom:32px;
}}
.chart-block{{
  background:#1e293b;border-radius:10px;padding:20px;
}}
.chart-block h3{{margin:0 0 16px;font-size:14px;color:#94a3b8;font-weight:500}}

/* ── Feature weights ── */
.fw-section{{
  background:#1e293b;border-radius:10px;padding:24px;margin-bottom:32px;
}}
.fw-section h3{{margin:0 0 4px;font-size:14px;color:#94a3b8;font-weight:500}}
.cv-auc{{font-size:13px;color:#64748b;margin:4px 0 16px}}
.cv-auc strong{{color:#94a3b8}}

/* ── Split details ── */
.split-grid{{
  display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));
  gap:12px;margin-bottom:32px;
}}
.split-card{{
  background:#1e293b;border-radius:8px;padding:16px;text-align:center;
}}
.split-card .val{{font-size:22px;font-weight:600;color:#f1f5f9}}
.split-card .lbl{{font-size:12px;color:#64748b;margin-top:4px}}

/* ── Recs ── */
.rec-panel{{margin-bottom:8px}}
.rec-panel summary{{
  cursor:pointer;padding:12px 16px;background:#1e293b;border-radius:8px;
  font-size:14px;font-weight:500;color:#e2e8f0;
  display:flex;align-items:center;gap:10px;
  list-style:none;
}}
.rec-panel summary::-webkit-details-marker{{display:none}}
.rec-panel summary::before{{
  content:'▸';font-size:12px;color:#64748b;transition:transform .15s;
}}
.rec-panel[open] summary::before{{transform:rotate(90deg)}}
.rec-dot{{width:10px;height:10px;border-radius:50%;display:inline-block;flex-shrink:0}}
.rec-count{{margin-left:auto;font-size:12px;color:#64748b;font-weight:400}}
.rec-list{{padding:8px 0 0}}
.rec-item{{
  display:grid;grid-template-columns:36px 1fr auto auto;
  gap:8px;align-items:baseline;
  padding:6px 16px;font-size:13px;
  border-bottom:1px solid #1e293b;
}}
.rec-rank{{color:#64748b;font-variant-numeric:tabular-nums;text-align:right}}
.rec-title{{color:#cbd5e1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}}
.rec-author{{color:#64748b;font-size:12px;white-space:nowrap}}
.rec-score{{color:#94a3b8;font-variant-numeric:tabular-nums;font-size:12px}}

/* ── Overlap ── */
.overlap-table{{
  width:100%;border-collapse:collapse;font-size:13px;margin-bottom:32px;
}}
.overlap-table th{{
  text-align:left;padding:8px 12px;color:#94a3b8;font-weight:500;
  border-bottom:2px solid #1e293b;
}}
.overlap-table td{{
  padding:8px 12px;border-bottom:1px solid #1e293b;
}}
.overlap-title{{color:#cbd5e1}}
.overlap-author{{color:#64748b;white-space:nowrap}}
.overlap-models{{display:flex;gap:6px;flex-wrap:wrap}}
.badge{{
  display:inline-block;padding:2px 8px;border-radius:4px;
  font-size:11px;font-weight:500;
  background:#334155;color:#94a3b8;
}}

/* ── Footer ── */
.footer{{text-align:center;font-size:12px;color:#475569;margin-top:48px}}

@media(max-width:700px){{
  .charts-grid{{grid-template-columns:1fr}}
  .rec-item{{grid-template-columns:30px 1fr auto}}
  .rec-author{{display:none}}
}}
</style>
</head>
<body>
<div class="container">

<!-- Hero -->
<div class="hero">
  <h1>Rekommend — Evaluation Dashboard</h1>
  <p class="subtitle">Temporal holdout evaluation across 4 recommender models</p>
  <div class="hero-stat">
    {esc(DISPLAY_NAMES[winner])} wins — NDCG@25 {winner_ndcg:.4f}
  </div>
  <p class="hero-detail">+{improvement:.1f}% over popularity baseline ({baseline_ndcg:.4f})</p>
</div>

<!-- Metrics table -->
<h2>Metrics Comparison</h2>
<table class="metrics-table">
  <thead>
    <tr>
      <th></th>
      {"".join(f'<th>{esc(DISPLAY_NAMES[m])}</th>' for m in MODELS)}
    </tr>
  </thead>
  <tbody>
    {table_rows}
  </tbody>
</table>

<!-- Charts -->
<h2>Visual Comparison</h2>
<div class="charts-grid">
  {charts_html}
</div>

<!-- Feature weights -->
<h2>Hybrid Feature Weights</h2>
<div class="fw-section">
  <h3>Logistic Regression Coefficients</h3>
  {cv_auc_line}
  {fw_svg}
</div>

<!-- Split details -->
<h2>Train / Test Split</h2>
<div class="split-grid">
  <div class="split-card">
    <div class="val">{esc(split["cutoff_date"])}</div>
    <div class="lbl">Cutoff Date</div>
  </div>
  <div class="split-card">
    <div class="val">{split["train_count"]}</div>
    <div class="lbl">Training Books</div>
  </div>
  <div class="split-card">
    <div class="val">{split["test_count"]}</div>
    <div class="lbl">Test Books</div>
  </div>
  <div class="split-card">
    <div class="val">{split["relevant_test_count"]}</div>
    <div class="lbl">Relevant (rating ≥ 4)</div>
  </div>
  <div class="split-card">
    <div class="val">{split["relevant_test_count"] / split["test_count"]:.0%}</div>
    <div class="lbl">Positive Rate</div>
  </div>
</div>

<!-- Recommendations -->
<h2>Top-25 Recommendations per Model</h2>
{recs_sections}

<!-- Overlap -->
<h2>Recommendation Overlap</h2>
<p style="font-size:13px;color:#64748b;margin-bottom:12px">
  Books appearing in 2+ models' top-25 lists
</p>
<table class="overlap-table">
  <thead><tr><th>Title</th><th>Author</th><th>Models</th></tr></thead>
  <tbody>{overlap_rows}</tbody>
</table>

<div class="footer">
  Generated by evaluate_all.py · Rekommend
</div>

</div>
</body>
</html>"""


# ── Main ─────────────────────────────────────────────────────────────────────


def main():
    print("Running all evaluators and recommenders...\n")
    run_scripts()

    print("Loading results...")
    metrics = load_metrics()
    recs = load_recs()

    print("Generating dashboard...")
    html_content = build_html(metrics, recs)

    out_path = DATA / "dashboard.html"
    out_path.write_text(html_content, encoding="utf-8")
    print(f"Dashboard written to {out_path}")

    url = out_path.as_uri()
    webbrowser.open(url)
    print(f"Opened {url}")


if __name__ == "__main__":
    main()
