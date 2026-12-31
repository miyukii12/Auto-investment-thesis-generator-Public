from __future__ import annotations

import base64
import io
import json
import os
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pydantic import BaseModel, Field
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from tenacity import retry, stop_after_attempt, wait_exponential

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="viridis")



MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash-lite")
os.environ["GEMINI_API_KEY"] = os.environ.get("GEMINI_API_KEY", "AIzaSyAyRxjdMZGS4Ga7ZgjWfKmnV4ntLJa_tVg")
MAX_SAMPLE_ROWS = 5
MAX_UNIQUE_VALUES = 8
CHART_SIZE_IN = 5.12         
CHART_DPI = 100
MAX_CHARTS = 3


class AnalysisPlan(BaseModel):
    """LLM-proposed analyses given a dataset profile."""

    suggested_analyses: list[str] = Field(
        description="Concrete statistical analyses that suit this dataset "
        "(e.g., 'correlation', 'outliers', 'clustering', 'time_series', "
        "'category_breakdown', 'geographic')."
    )
    key_columns: list[str] = Field(
        description="Columns most likely to drive insight."
    )
    rationale: str = Field(
        description="2-3 sentence justification tailored to this dataset."
    )


@dataclass
class DatasetProfile:
    """Lightweight summary shipped to the LLM - never the full dataset."""

    filename: str
    n_rows: int
    n_cols: int
    columns: list[str]
    dtypes: dict[str, str]
    missing: dict[str, int]
    numeric_summary: dict[str, dict[str, float]]
    sample_rows: list[dict[str, Any]]
    categorical_examples: dict[str, list[Any]]
    datetime_columns: list[str]

    def to_prompt_dict(self) -> dict[str, Any]:
        return {
            "filename": self.filename,
            "shape": {"rows": self.n_rows, "cols": self.n_cols},
            "columns": self.columns,
            "dtypes": self.dtypes,
            "missing_counts": self.missing,
            "numeric_summary": self.numeric_summary,
            "sample_rows": self.sample_rows,
            "categorical_examples": self.categorical_examples,
            "datetime_columns": self.datetime_columns,
        }


@dataclass
class AnalysisResults:
    """Everything we computed locally - only small summaries go to the LLM."""

    profile: DatasetProfile
    correlation: pd.DataFrame | None = None
    top_correlations: list[tuple[str, str, float]] = field(default_factory=list)
    outliers: dict[str, int] = field(default_factory=dict)
    clusters: dict[str, Any] | None = None
    category_breakdown: dict[str, dict[str, int]] = field(default_factory=dict)
    time_series: dict[str, Any] | None = None

    def summary_for_llm(self) -> dict[str, Any]:
        """Compact summary - keeps token usage low."""
        return {
            "top_correlations": [
                {"a": a, "b": b, "r": round(r, 3)}
                for a, b, r in self.top_correlations[:10]
            ],
            "outlier_counts": self.outliers,
            "clusters": self.clusters,
            "category_breakdown": self.category_breakdown,
            "time_series": self.time_series,
        }



def load_csv(path: Path) -> pd.DataFrame:
    """Read CSV with sensible encoding fallbacks."""
    for enc in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False)
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"Could not decode {path} with common encodings.")


def profile_dataset(df: pd.DataFrame, filename: str) -> DatasetProfile:
    """Build a compact profile safe to send to the LLM."""

    datetime_cols: list[str] = []
    for col in df.select_dtypes(include=["object"]).columns:
        sample = df[col].dropna().astype(str).head(30)
        if sample.empty:
            continue
        parsed = pd.to_datetime(sample, errors="coerce", utc=False)
        if parsed.notna().sum() >= max(3, int(0.6 * len(sample))):
            datetime_cols.append(col)
            df[col] = pd.to_datetime(df[col], errors="coerce")

    for col in df.select_dtypes(include=["datetime64[ns]", "datetime64[ns, UTC]"]).columns:
        if col not in datetime_cols:
            datetime_cols.append(col)

    numeric_df = df.select_dtypes(include="number")
    numeric_summary: dict[str, dict[str, float]] = {}
    for col in numeric_df.columns:
        desc = numeric_df[col].describe()
        numeric_summary[col] = {
            k: (None if pd.isna(desc[k]) else round(float(desc[k]), 4))
            for k in ("mean", "std", "min", "25%", "50%", "75%", "max")
        }

    cat_examples: dict[str, list[Any]] = {}
    for col in df.select_dtypes(include=["object", "category"]).columns:
        uniques = df[col].dropna().astype(str).unique()[:MAX_UNIQUE_VALUES]
        cat_examples[col] = [str(x)[:80] for x in uniques]

    sample = df.head(MAX_SAMPLE_ROWS).copy()
    for col in sample.columns:
        if pd.api.types.is_datetime64_any_dtype(sample[col]):
            sample[col] = sample[col].astype(str)
    sample_rows = json.loads(sample.to_json(orient="records", default_handler=str))

    return DatasetProfile(
        filename=filename,
        n_rows=int(df.shape[0]),
        n_cols=int(df.shape[1]),
        columns=list(df.columns),
        dtypes={c: str(df[c].dtype) for c in df.columns},
        missing={c: int(df[c].isna().sum()) for c in df.columns},
        numeric_summary=numeric_summary,
        sample_rows=sample_rows,
        categorical_examples=cat_examples,
        datetime_columns=datetime_cols,
    )



def compute_correlation(df: pd.DataFrame) -> tuple[pd.DataFrame | None, list[tuple[str, str, float]]]:
    numeric = df.select_dtypes(include="number")
    if numeric.shape[1] < 2:
        return None, []
    corr = numeric.corr(numeric_only=True)
    pairs: list[tuple[str, str, float]] = []
    cols = corr.columns.tolist()
    for i, a in enumerate(cols):
        for b in cols[i + 1 :]:
            r = corr.loc[a, b]
            if pd.notna(r):
                pairs.append((a, b, float(r)))
    pairs.sort(key=lambda t: abs(t[2]), reverse=True)
    return corr, pairs


def detect_outliers_iqr(df: pd.DataFrame) -> dict[str, int]:
    """Count per-column outliers via the 1.5*IQR rule."""
    out: dict[str, int] = {}
    for col in df.select_dtypes(include="number").columns:
        s = df[col].dropna()
        if len(s) < 10:
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        mask = (s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)
        count = int(mask.sum())
        if count:
            out[col] = count
    return dict(sorted(out.items(), key=lambda kv: kv[1], reverse=True)[:10])


def cluster_dataset(df: pd.DataFrame, k: int = 3) -> dict[str, Any] | None:
    """KMeans on standardized numeric columns - returns per-cluster sizes."""
    numeric = df.select_dtypes(include="number").dropna(axis=1, how="all")
    if numeric.shape[1] < 2 or numeric.shape[0] < max(20, k * 5):
        return None
    data = numeric.fillna(numeric.median(numeric_only=True))
    scaled = StandardScaler().fit_transform(data)
    try:
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(scaled)
    except Exception:
        return None
    labels = km.labels_
    sizes = pd.Series(labels).value_counts().sort_index().to_dict()
    # Mean of each numeric feature per cluster - limit to top 6 columns by variance.
    top_cols = data.var().sort_values(ascending=False).head(6).index.tolist()
    centroid_df = data.assign(cluster=labels).groupby("cluster")[top_cols].mean()
    return {
        "k": k,
        "sizes": {int(k): int(v) for k, v in sizes.items()},
        "feature_means_per_cluster": {
            int(c): {col: round(float(v), 3) for col, v in row.items()}
            for c, row in centroid_df.iterrows()
        },
        "features_used": top_cols,
        "_labels": labels,
        "_scaled_2d_cols": top_cols[:2],
        "_scaled_2d": data[top_cols[:2]].values if len(top_cols) >= 2 else None,
    }


def category_breakdown(df: pd.DataFrame) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for col in df.select_dtypes(include=["object", "category"]).columns:
        vc = df[col].astype(str).value_counts().head(5)
        if len(vc) > 1 and vc.sum() > 5:
            out[col] = {str(k): int(v) for k, v in vc.items()}
    # Limit breadth
    return dict(list(out.items())[:5])


def time_series_summary(df: pd.DataFrame, datetime_cols: list[str]) -> dict[str, Any] | None:
    if not datetime_cols:
        return None
    date_col = datetime_cols[0]
    numeric = df.select_dtypes(include="number")
    if numeric.empty:
        return None
    target = numeric.var().sort_values(ascending=False).index[0]
    s = df[[date_col, target]].dropna()
    if len(s) < 12:
        return None
    s = s.set_index(date_col).sort_index()
  
    span_days = (s.index.max() - s.index.min()).days if hasattr(s.index.max() - s.index.min(), "days") else 0
    freq = "YE" if span_days > 365 * 4 else "ME" if span_days > 180 else "D"
    resampled = s[target].resample(freq).mean().dropna()
    return {
        "date_column": date_col,
        "target": target,
        "frequency": freq,
        "points": [{"t": str(idx.date()), "v": round(float(v), 3)} for idx, v in resampled.items()][:24],
    }




def _new_fig() -> tuple[plt.Figure, plt.Axes]:
    return plt.subplots(figsize=(CHART_SIZE_IN, CHART_SIZE_IN), dpi=CHART_DPI)


def save_correlation_heatmap(corr: pd.DataFrame, path: Path) -> Path | None:
    if corr is None or corr.shape[0] < 2:
        return None
    fig, ax = _new_fig()
    cols = corr.columns
    if len(cols) > 12:  # keep labels readable
        top = corr.abs().sum().sort_values(ascending=False).head(12).index
        corr = corr.loc[top, top]
    sns.heatmap(
        corr,
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        annot=len(corr) <= 8,
        fmt=".2f",
        square=True,
        cbar_kws={"shrink": 0.7},
        ax=ax,
    )
    ax.set_title("Correlation Between Numeric Features", fontsize=11, pad=10)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=CHART_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def save_distribution_chart(df: pd.DataFrame, outliers: dict[str, int], path: Path) -> Path | None:
    """Box plot of top-variance numeric columns - highlights outlier structure."""
    numeric = df.select_dtypes(include="number")
    if numeric.empty:
        return None
    # Pick up to 6 columns: start with outlier-rich ones, fall back to high-variance.
    preferred = list(outliers.keys())
    remaining = [c for c in numeric.var().sort_values(ascending=False).index if c not in preferred]
    chosen = (preferred + remaining)[:6]
    if not chosen:
        return None

    sub = numeric[chosen].dropna(how="all")
    scaled = (sub - sub.mean()) / sub.std(ddof=0).replace(0, 1)
    fig, ax = _new_fig()
    sns.boxplot(data=scaled, orient="h", ax=ax, palette="viridis", fliersize=2.5)
    ax.set_title("Outlier Structure Across Key Numeric Features\n(z-scored)", fontsize=11, pad=10)
    ax.set_xlabel("Standardized value (std devs from mean)", fontsize=9)
    ax.set_ylabel("")
    plt.yticks(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=CHART_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def save_cluster_chart(clusters: dict[str, Any] | None, path: Path) -> Path | None:
    if not clusters or clusters.get("_scaled_2d") is None:
        return None
    points = clusters["_scaled_2d"]
    labels = clusters["_labels"]
    col_names = clusters["_scaled_2d_cols"]
    fig, ax = _new_fig()
    scatter = ax.scatter(
        points[:, 0],
        points[:, 1],
        c=labels,
        cmap="viridis",
        alpha=0.55,
        s=14,
        edgecolors="none",
    )
    ax.set_title(f"K-Means Clusters (k={clusters['k']})", fontsize=11, pad=10)
    ax.set_xlabel(col_names[0], fontsize=9)
    ax.set_ylabel(col_names[1], fontsize=9)
    legend = ax.legend(
        *scatter.legend_elements(),
        title="Cluster",
        loc="best",
        fontsize=8,
        title_fontsize=9,
    )
    ax.add_artist(legend)
    fig.tight_layout()
    fig.savefig(path, dpi=CHART_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def save_time_series_chart(ts: dict[str, Any] | None, df: pd.DataFrame, path: Path) -> Path | None:
    if not ts:
        return None
    date_col = ts["date_column"]
    target = ts["target"]
    s = df[[date_col, target]].dropna().set_index(date_col).sort_index()
    if s.empty:
        return None
    resampled = s[target].resample(ts["frequency"]).mean().dropna()
    if len(resampled) < 4:
        return None
    fig, ax = _new_fig()
    resampled.plot(ax=ax, color="#3b7dd8", lw=1.8, marker="o", markersize=3)
    ax.set_title(f"Trend of {target} over time", fontsize=11, pad=10)
    ax.set_xlabel(date_col, fontsize=9)
    ax.set_ylabel(target, fontsize=9)
    ax.tick_params(axis="x", labelsize=8, rotation=30)
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=CHART_DPI, bbox_inches="tight")
    plt.close(fig)
    return path





def _get_llm(temperature: float = 0.4):
    """Import langchain lazily so module import doesn't crash without key."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "No API key. Set GOOGLE_API_KEY or GEMINI_API_KEY before running."
        )
    return ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        temperature=temperature,
        google_api_key=api_key,
        max_retries=3,
    )


@retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=2, min=4, max=30))
def llm_plan_analyses(profile: DatasetProfile) -> AnalysisPlan:
    """Function-calling style: ask the LLM to suggest which analyses fit best."""
    llm = _get_llm(temperature=0.2)
    structured = llm.with_structured_output(AnalysisPlan)
    system = (
        "You are a data-analysis planner. Given a dataset profile, choose the "
        "analyses that will yield the most insight. Be concrete and concise."
    )
    user = (
        "Here is a JSON profile of a dataset. Suggest which of these analysis "
        "families apply and which columns to focus on:\n"
        "- correlation\n- outliers\n- clustering\n- time_series\n"
        "- category_breakdown\n- geographic\n- distribution\n\n"
        f"Profile:\n{json.dumps(profile.to_prompt_dict(), default=str, indent=2)[:6000]}"
    )
    return structured.invoke([("system", system), ("user", user)])


@retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=2, min=4, max=30))
def llm_vision_read_charts(chart_paths: list[Path]) -> str:
    """Pass generated charts back to the LLM for visual interpretation."""
    if not chart_paths:
        return ""
    from langchain_core.messages import HumanMessage

    llm = _get_llm(temperature=0.3)
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "These charts summarize an unknown dataset. For each chart, in 2 "
                "bullet points, identify the single most visually striking "
                "pattern and one concrete question it raises. Reply in markdown "
                "with one heading per chart (Chart 1, Chart 2, ...)."
            ),
        }
    ]
    for p in chart_paths:
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{b64}"},
        })
    resp = llm.invoke([HumanMessage(content=content)])
    return resp.content if isinstance(resp.content, str) else str(resp.content)


@retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=2, min=4, max=30))
def llm_narrate_story(
    profile: DatasetProfile,
    results: AnalysisResults,
    plan: AnalysisPlan,
    chart_files: list[Path],
    chart_commentary: str,
) -> str:
    """Final call: compose the README.md story."""
    llm = _get_llm(temperature=0.6)
    image_refs = "\n".join(f"![{p.stem}]({p.name})" for p in chart_files)
    system = (
        "You are a senior data analyst and a skilled storyteller. Produce a "
        "polished README.md that reads like a short, engaging report. Use "
        "proper Markdown: a title, short intro, sections with ## headers, "
        "bullet lists where useful, and **bold** to emphasize the most "
        "important findings. Never invent numbers that are not in the inputs."
    )
    user = (
        f"Dataset profile (compact):\n{json.dumps(profile.to_prompt_dict(), default=str)[:3500]}\n\n"
        f"LLM analysis plan:\n{plan.model_dump_json()}\n\n"
        f"Local analysis summary:\n{json.dumps(results.summary_for_llm(), default=str)[:3500]}\n\n"
        f"Visual interpretation of the charts:\n{chart_commentary[:2000]}\n\n"
        "Write a README.md that:\n"
        "1. Opens with a one-sentence hook describing the dataset.\n"
        "2. Has a ## The Data section (size, columns, notable missingness).\n"
        "3. Has a ## What We Did section explaining the analyses in plain English.\n"
        "4. Has a ## What We Found section with the 3-5 most interesting insights "
        "   - use bullets and bold.\n"
        "5. Has a ## What To Do With This section with concrete implications.\n"
        f"6. Embeds the charts at meaningful points using these references verbatim:\n{image_refs}\n\n"
        "Keep it under ~500 words. Be specific, not generic."
    )
    resp = llm.invoke([("system", system), ("user", user)])
    return resp.content if isinstance(resp.content, str) else str(resp.content)





def run(csv_path: Path) -> None:

    if not (os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")):
        raise RuntimeError(
            "No API key found. Set GOOGLE_API_KEY (or GEMINI_API_KEY) before "
            "running. Get a free key at https://aistudio.google.com/apikey"
        )
    print(f"[autolysis] Loading {csv_path.name} ...", flush=True)
    df = load_csv(csv_path)
    profile = profile_dataset(df, csv_path.name)
    print(f"[autolysis] Profile: {profile.n_rows} rows x {profile.n_cols} cols", flush=True)


    print("[autolysis] Asking the LLM for an analysis plan ...", flush=True)
    try:
        plan = llm_plan_analyses(profile)
    except Exception as exc:
        print(f"[autolysis] Plan call failed ({exc}); falling back to defaults.", flush=True)
        plan = AnalysisPlan(
            suggested_analyses=["correlation", "outliers", "clustering"],
            key_columns=profile.columns[:5],
            rationale="Fallback plan: LLM planning unavailable.",
        )

    results = AnalysisResults(profile=profile)
    print("[autolysis] Running generic analyses ...", flush=True)
    results.correlation, results.top_correlations = compute_correlation(df)
    results.outliers = detect_outliers_iqr(df)
    results.clusters = cluster_dataset(df)
    results.category_breakdown = category_breakdown(df)
    results.time_series = time_series_summary(df, profile.datetime_columns)

    print("[autolysis] Rendering charts ...", flush=True)
    out_dir = Path.cwd() / csv_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    priority = plan.suggested_analyses
    candidates = [
        (
            "correlation",
            out_dir / "correlation_heatmap.png",
            lambda p: save_correlation_heatmap(results.correlation, p),
        ),
        (
            "outliers",
            out_dir / "distribution_outliers.png",
            lambda p: save_distribution_chart(df, results.outliers, p),
        ),
        (
            "clustering",
            out_dir / "clusters.png",
            lambda p: save_cluster_chart(results.clusters, p),
        ),
        (
            "time_series",
            out_dir / "time_series.png",
            lambda p: save_time_series_chart(results.time_series, df, p),
        ),
    ]

    candidates.sort(key=lambda c: 0 if c[0] in priority else 1)
    chart_files: list[Path] = []
    for name, path, fn in candidates:
        if len(chart_files) >= MAX_CHARTS:
            break
        produced = fn(path)
        if produced is not None:
            chart_files.append(produced)
            print(f"[autolysis]   + {produced.name}", flush=True)

    if not chart_files:

        fig, ax = _new_fig()
        missing = pd.Series(profile.missing).sort_values(ascending=False).head(10)
        missing.plot(kind="barh", ax=ax, color="#3b7dd8")
        ax.set_title("Missing Values per Column (top 10)", fontsize=11, pad=10)
        ax.set_xlabel("Count of missing values", fontsize=9)
        fig.tight_layout()
        fallback = out_dir / "missing_values.png"
        fig.savefig(fallback, dpi=CHART_DPI, bbox_inches="tight")
        plt.close(fig)
        chart_files.append(fallback)


    print("[autolysis] Asking the LLM to interpret the charts ...", flush=True)
    try:
        chart_commentary = llm_vision_read_charts(chart_files)
    except Exception as exc:
        print(
            f"[autolysis] Vision call failed ({type(exc).__name__}: {exc}); "
            "continuing without it.",
            flush=True,
        )
        chart_commentary = ""

 
    print("[autolysis] Asking the LLM to narrate the story ...", flush=True)
    try:
        readme = llm_narrate_story(profile, results, plan, chart_files, chart_commentary)
    except Exception as exc:
        print(f"[autolysis] Narration failed ({exc}); writing a minimal fallback README.", flush=True)
        readme = _fallback_readme(profile, results, chart_files)

    readme_path = out_dir / "README.md"
    readme_path.write_text(readme, encoding="utf-8")
    print(f"[autolysis] Wrote {readme_path}", flush=True)
    print(f"[autolysis] Done. {len(chart_files)} chart(s) + README.md in {out_dir}", flush=True)


def _fallback_readme(profile: DatasetProfile, results: AnalysisResults, chart_files: list[Path]) -> str:
    """Minimal, deterministic README if every LLM call fails."""
    lines = [f"# Automated Analysis of `{profile.filename}`", ""]
    lines.append(f"The dataset has **{profile.n_rows:,}** rows and **{profile.n_cols}** columns.")
    lines.append("")
    lines.append("## Columns")
    for c, t in profile.dtypes.items():
        lines.append(f"- `{c}` ({t}) - {profile.missing.get(c, 0)} missing")
    if results.top_correlations:
        lines += ["", "## Top Correlations"]
        for a, b, r in results.top_correlations[:5]:
            lines.append(f"- `{a}` vs `{b}`: **r = {r:.2f}**")
    lines += ["", "## Charts"]
    for p in chart_files:
        lines.append(f"![{p.stem}]({p.name})")
    return "\n".join(lines) + "\n"


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: uv run autolysis.py <dataset.csv>", file=sys.stderr)
        sys.exit(2)
    csv_path = Path(sys.argv[1]).expanduser().resolve()
    if not csv_path.exists():
        print(f"Error: file not found: {csv_path}", file=sys.stderr)
        sys.exit(1)
    try:
        run(csv_path)
    except Exception as exc:
        print(f"[autolysis] Fatal error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
