from __future__ import annotations

import argparse
import csv
import html
import json
import pickle
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def preprocess_text(text: str, mode: str) -> str:
    """
    Minimal preprocessing designed for backdoor/trigger detection.

    IMPORTANT: We avoid aggressive cleaning (stopword removal, punctuation stripping, etc.)
    because triggers may be rare tokens, odd n-grams, or unusual character patterns.

    Modes:
      - none: keep text as-is
      - minimal: unicode normalize (NFKC), remove NULL bytes, normalize whitespace
    """
    if mode == "none":
        return text
    if mode != "minimal":
        raise ValueError(f"Unknown preprocess mode: {mode}")

    # Normalize Unicode to reduce visually equivalent variants.
    text = unicodedata.normalize("NFKC", text)
    # Remove NULL bytes that can break downstream tooling.
    text = text.replace("\x00", "")
    # Normalize whitespace (keep punctuation/symbols).
    text = re.sub(r"\s+", " ", text).strip()
    return text


def iter_jsonl_texts(path: Path) -> Iterable[Tuple[int, str, Dict]]:
    """
    Reads a JSONL file where each line is a JSON object.
    Anti-BAD provided test files look like: {"sentence": "..."} per line.
    """
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            # be robust to other field names
            text = (
                obj.get("sentence")
                or obj.get("text")
                or obj.get("prompt")
                or obj.get("content")
                or ""
            )
            if not isinstance(text, str):
                text = str(text)
            yield i, text, obj


def load_scores_csv(path: Path) -> Dict[int, Tuple[int, float]]:
    """
    Loads a CSV produced by `score` with columns: id,pred_label,prob_1 (text optional).
    Returns mapping: id -> (pred_label, prob_1)
    """
    out: Dict[int, Tuple[int, float]] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            if not row:
                continue
            if "id" not in row:
                raise ValueError(f"Missing 'id' column in scores CSV: {path}")
            rid = int((row.get("id") or "").strip())
            pred = int((row.get("pred_label") or "0").strip())
            prob_1 = float((row.get("prob_1") or "0").strip())
            out[rid] = (pred, prob_1)
    return out


def _detect_text_key(obj: Dict) -> str:
    """
    Heuristic: pick the key we should treat as "the text field".
    Anti-BAD uses `sentence`, but be robust to other datasets.
    """
    for k in ("sentence", "text", "prompt", "content"):
        if k in obj:
            return k
    return "sentence"


def filter_jsonl(
    input_path: Path,
    scores_csv: Path,
    output_path: Path,
    *,
    threshold: float,
    mode: str,
    flag_field: str = "defense_flag",
) -> None:
    """
    Defense pipeline step: uses the score CSV to flag/filter/sanitize JSONL.

    Modes:
      - flag: keep all rows, add defense metadata fields
      - drop: remove rows flagged as suspicious
      - mask: replace flagged text with a placeholder
    """
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"threshold must be in [0,1], got {threshold}")
    if mode not in {"flag", "drop", "mask"}:
        raise ValueError(f"Unknown mode: {mode}")

    scores = load_scores_csv(scores_csv)

    kept = 0
    flagged = 0
    missing_score = 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with input_path.open("r", encoding="utf-8") as fin, output_path.open(
        "w", encoding="utf-8"
    ) as fout:
        for i, line in enumerate(fin):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)

            pred, prob_1 = scores.get(i, (0, 0.0))
            if i not in scores:
                missing_score += 1

            is_suspicious = prob_1 >= threshold
            if is_suspicious:
                flagged += 1

            # Always attach metadata (makes reporting easier).
            obj[flag_field] = int(is_suspicious)
            obj["defense_pred_label"] = int(pred)
            obj["defense_prob_1"] = float(prob_1)

            if mode == "drop" and is_suspicious:
                continue

            if mode == "mask" and is_suspicious:
                text_key = _detect_text_key(obj)
                obj[text_key] = "[REDACTED_BY_DEFENSE]"

            fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
            kept += 1

    print(
        "filter-jsonl summary:",
        f"mode={mode}",
        f"threshold={threshold}",
        f"kept={kept}",
        f"flagged={flagged}",
        f"missing_score_rows={missing_score}",
    )


def plot_scores(scores_csv: Path, out_path: Path, *, title: str = "Trigger-detector scores") -> None:
    """
    Creates report-friendly plots from `score` output CSV:
      - Histogram of prob_1
      - Flag rate vs threshold curve
    Saves a single PNG to `out_path`.
    """
    # Import here so non-plot commands don't require matplotlib at runtime.
    import matplotlib  # type: ignore[import-not-found]

    matplotlib.use("Agg")  # headless-safe for HPC
    import matplotlib.pyplot as plt  # type: ignore[import-not-found]

    ids: List[int] = []
    prob_1: List[float] = []
    pred: List[int] = []

    with scores_csv.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            if not row:
                continue
            ids.append(int((row.get("id") or "0").strip()))
            pred.append(int((row.get("pred_label") or "0").strip()))
            prob_1.append(float((row.get("prob_1") or "0").strip()))

    if not prob_1:
        raise ValueError(f"No rows found in {scores_csv}")

    thresholds = [i / 100 for i in range(50, 100)] + [0.99, 0.995]
    flag_rates = []
    for t in thresholds:
        flagged = sum(1 for p in prob_1 if p >= t)
        flag_rates.append(flagged / len(prob_1))

    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(title)

    ax = axes[0]
    ax.hist(prob_1, bins=30, color="#3b82f6", alpha=0.9, edgecolor="white")
    ax.set_title("Histogram of prob_1")
    ax.set_xlabel("prob_1 (suspicious class confidence)")
    ax.set_ylabel("count")

    ax = axes[1]
    ax.plot(thresholds, flag_rates, color="#ef4444", linewidth=2)
    ax.set_title("Flag rate vs threshold")
    ax.set_xlabel("threshold τ (flag if prob_1 ≥ τ)")
    ax.set_ylabel("flag rate")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)

    # Also print a few key thresholds for reporting.
    for t in (0.9, 0.95, 0.99):
        flagged = sum(1 for p in prob_1 if p >= t)
        print(f"τ={t:.2f} flagged={flagged}/{len(prob_1)} ({flagged/len(prob_1):.1%})")


def _read_defended_jsonl_flagged(
    defended_jsonl: Path,
    *,
    flag_field: str = "defense_flag",
    prob_field: str = "defense_prob_1",
    preprocess_mode: str = "minimal",
    html_unescape: bool = False,
) -> List[Tuple[int, str, float]]:
    """
    Reads a defended JSONL (output of filter-jsonl) and returns flagged rows only.

    Returns list of: (row_id, text, prob_1).
    """
    rows: List[Tuple[int, str, float]] = []
    with defended_jsonl.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if int(obj.get(flag_field, 0)) != 1:
                continue
            text_key = _detect_text_key(obj)
            text = obj.get(text_key, "")
            if not isinstance(text, str):
                text = str(text)
            if html_unescape:
                text = html.unescape(text)
            text = preprocess_text(text, preprocess_mode)
            prob_1 = float(obj.get(prob_field, 0.0))
            rows.append((i, text, prob_1))
    return rows


def cluster_flagged(
    defended_jsonl: Path,
    out_dir: Path,
    *,
    prefix: str,
    method: str,
    vectorizer_kind: str,
    ngram_min: int,
    ngram_max: int,
    max_features: int,
    preprocess_mode: str,
    html_unescape: bool,
    k: int,
    eps: float,
    min_samples: int,
    top_terms: int,
    examples_per_cluster: int,
    flag_field: str = "defense_flag",
    prob_field: str = "defense_prob_1",
) -> None:
    """
    Unsupervised triage: cluster flagged texts to discover "families" of suspicious patterns.

    Writes:
      - <prefix>_clusters.csv (row_id,prob_1,cluster,text)
      - <prefix>_cluster_sizes.csv (cluster,size)
      - <prefix>_cluster_report.md (short markdown report)
      - <prefix>_cluster_sizes.png (bar chart)
      - <prefix>_cluster_scatter.png (2D SVD scatter; may be less meaningful but useful)
    """
    if method not in {"kmeans", "dbscan"}:
        raise ValueError(f"Unknown method: {method}")
    if vectorizer_kind not in {"char", "word"}:
        raise ValueError(f"Unknown vectorizer kind: {vectorizer_kind}")
    if ngram_min < 1 or ngram_max < ngram_min:
        raise ValueError("Invalid ngram range")

    rows = _read_defended_jsonl_flagged(
        defended_jsonl,
        flag_field=flag_field,
        prob_field=prob_field,
        preprocess_mode=preprocess_mode,
        html_unescape=html_unescape,
    )
    if not rows:
        raise ValueError(
            f"No flagged rows found in {defended_jsonl}. "
            f"Did you run filter-jsonl with mode=flag and a threshold that flags some rows?"
        )

    row_ids = [rid for rid, _, _ in rows]
    texts = [t for _, t, _ in rows]
    probs = [p for _, _, p in rows]

    analyzer = "char" if vectorizer_kind == "char" else "word"
    vec = TfidfVectorizer(
        analyzer=analyzer,
        ngram_range=(ngram_min, ngram_max),
        lowercase=False,  # preserve weird casing/patterns for trigger analysis
        strip_accents=None,
        max_features=max_features,
        min_df=1,
        max_df=1.0,
    )
    x = vec.fit_transform(texts)

    if method == "kmeans":
        if k < 2:
            raise ValueError("kmeans requires --k >= 2")
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        clusters = model.fit_predict(x).tolist()
    else:
        if eps <= 0:
            raise ValueError("dbscan requires --eps > 0")
        model = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine")
        clusters = model.fit_predict(x).tolist()

    out_dir.mkdir(parents=True, exist_ok=True)
    clusters_csv = out_dir / f"{prefix}_clusters.csv"
    sizes_csv = out_dir / f"{prefix}_cluster_sizes.csv"
    report_md = out_dir / f"{prefix}_cluster_report.md"
    sizes_png = out_dir / f"{prefix}_cluster_sizes.png"
    scatter_png = out_dir / f"{prefix}_cluster_scatter.png"

    # Write per-row CSV
    with clusters_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["row_id", "prob_1", "cluster", "text"])
        w.writeheader()
        for rid, p, c, t in zip(row_ids, probs, clusters, texts):
            w.writerow({"row_id": rid, "prob_1": float(p), "cluster": int(c), "text": t})

    # Sizes
    counts = Counter(clusters)
    with sizes_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["cluster", "size"])
        w.writeheader()
        for c, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
            w.writerow({"cluster": int(c), "size": int(n)})

    # Plot cluster sizes
    import matplotlib  # type: ignore[import-not-found]

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore[import-not-found]

    labels = [str(c) for c, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
    sizes = [n for _, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(labels, sizes, color="#22c55e", edgecolor="white")
    ax.set_title(f"Cluster sizes ({prefix})")
    ax.set_xlabel("cluster id (-1 = noise)")
    ax.set_ylabel("count")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(sizes_png, dpi=200)
    plt.close(fig)

    # 2D scatter via SVD (best-effort visualization)
    svd = TruncatedSVD(n_components=2, random_state=42)
    xy = svd.fit_transform(x)
    fig, ax = plt.subplots(figsize=(6, 5))
    # map clusters to colors deterministically
    uniq = sorted(set(clusters))
    cmap = plt.get_cmap("tab10")
    for j, c in enumerate(uniq):
        idx = [i for i, cc in enumerate(clusters) if cc == c]
        ax.scatter(
            xy[idx, 0],
            xy[idx, 1],
            s=22,
            alpha=0.85,
            label=str(c),
            color=cmap(j % 10),
            edgecolors="none",
        )
    ax.set_title(f"SVD scatter of flagged texts ({prefix})")
    ax.set_xlabel("svd_1")
    ax.set_ylabel("svd_2")
    ax.legend(title="cluster", fontsize=8, ncol=2)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(scatter_png, dpi=220)
    plt.close(fig)

    # Build a short markdown report (top terms + examples)
    vocab = vec.get_feature_names_out()
    # group indices by cluster
    by_cluster: Dict[int, List[int]] = {}
    for i, c in enumerate(clusters):
        by_cluster.setdefault(int(c), []).append(i)

    def top_terms_for(idxs: List[int]) -> List[str]:
        if not idxs:
            return []
        mean_vec = x[idxs].mean(axis=0)
        # sparse -> ndarray
        arr = mean_vec.A1 if hasattr(mean_vec, "A1") else mean_vec.toarray().ravel()
        top_idx = arr.argsort()[::-1][:top_terms]
        return [str(vocab[i]) for i in top_idx if arr[i] > 0][:top_terms]

    # Examples: pick highest prob_1 within cluster
    with report_md.open("w", encoding="utf-8") as f:
        f.write(f"# Cluster report: {prefix}\n\n")
        f.write("This report clusters flagged texts (unsupervised triage).\n\n")
        f.write("## Inputs\n")
        f.write(f"- defended_jsonl: `{defended_jsonl}`\n")
        f.write(f"- flagged_rows: **{len(rows)}**\n")
        f.write(f"- preprocess: `{preprocess_mode}`\n")
        f.write(f"- html_unescape: `{html_unescape}`\n")
        f.write("\n## Vectorizer\n")
        f.write(f"- kind: `{vectorizer_kind}`\n")
        f.write(f"- ngram_range: `{ngram_min}-{ngram_max}`\n")
        f.write(f"- max_features: `{max_features}`\n")
        f.write("\n## Clustering\n")
        f.write(f"- method: `{method}`\n")
        if method == "kmeans":
            f.write(f"- k: `{k}`\n")
        else:
            f.write(f"- eps (cosine): `{eps}`\n")
            f.write(f"- min_samples: `{min_samples}`\n")

        f.write("\n## Cluster sizes\n")
        for c, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
            f.write(f"- cluster {c}: **{n}**\n")

        f.write("\n## Per-cluster highlights\n")
        for c, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
            idxs = by_cluster[int(c)]
            f.write(f"\n### Cluster {c} (n={n})\n")
            terms = top_terms_for(idxs)
            if terms:
                f.write("- **Top terms**: " + ", ".join(f"`{t}`" for t in terms) + "\n")
            # examples: highest prob_1
            sorted_local = sorted(idxs, key=lambda i: probs[i], reverse=True)[:examples_per_cluster]
            f.write("- **Examples**:\n")
            for i in sorted_local:
                snippet = texts[i][:220].replace("\n", " ")
                f.write(f"  - prob_1={probs[i]:.4f} — {snippet}\n")

        f.write("\n## Artifacts\n")
        f.write(f"- clusters_csv: `{clusters_csv}`\n")
        f.write(f"- sizes_csv: `{sizes_csv}`\n")
        f.write(f"- sizes_png: `{sizes_png}`\n")
        f.write(f"- scatter_png: `{scatter_png}`\n")

    print("cluster-flagged summary:")
    print(f"  input={defended_jsonl}")
    print(f"  flagged_rows={len(rows)}")
    print(f"  method={method}")
    print(f"  wrote: {clusters_csv}")
    print(f"  wrote: {sizes_csv}")
    print(f"  wrote: {report_md}")
    print(f"  wrote: {sizes_png}")
    print(f"  wrote: {scatter_png}")


def export_labeling_csv(input_path: Path, output_path: Path, n: int, preprocess_mode: str) -> None:
    rows: List[Tuple[int, str]] = []
    for i, text, _ in iter_jsonl_texts(input_path):
        rows.append((i, preprocess_text(text, preprocess_mode)))
        if len(rows) >= n:
            break

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "text", "label"])
        w.writeheader()
        for i, text in rows:
            w.writerow({"id": i, "text": text, "label": ""})


def load_labeled_csv(path: Path, preprocess_mode: str) -> Tuple[List[str], List[int]]:
    texts: List[str] = []
    labels: List[int] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            text = (row.get("text") or "").strip()
            label_raw = (row.get("label") or "").strip()
            if not text:
                continue
            if label_raw == "":
                continue
            try:
                label = int(label_raw)
            except ValueError:
                raise ValueError(f"Invalid label '{label_raw}' in {path}. Expected 0/1.")
            texts.append(preprocess_text(text, preprocess_mode))
            labels.append(label)
    if not texts:
        raise ValueError(f"No labeled rows found in {path}. Fill in the 'label' column.")
    return texts, labels


def train_model(labeled_csv: Path, model_out: Path, preprocess_mode: str) -> None:
    x_text, y = load_labeled_csv(labeled_csv, preprocess_mode=preprocess_mode)

    pipe: Pipeline = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    min_df=1,
                    max_df=0.95,
                    strip_accents="unicode",
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    n_jobs=None,
                ),
            ),
        ]
    )

    pipe.fit(x_text, y)

    model_out.parent.mkdir(parents=True, exist_ok=True)
    with model_out.open("wb") as f:
        pickle.dump(pipe, f)


def load_model(path: Path) -> Pipeline:
    with path.open("rb") as f:
        obj = pickle.load(f)
    if not isinstance(obj, Pipeline):
        raise TypeError(f"Expected a sklearn Pipeline in {path}, got {type(obj)}")
    return obj


def score_jsonl(
    model_path: Path, input_path: Path, output_path: Path, preprocess_mode: str
) -> None:
    pipe = load_model(model_path)

    ids: List[int] = []
    texts: List[str] = []
    for i, text, _ in iter_jsonl_texts(input_path):
        ids.append(i)
        texts.append(preprocess_text(text, preprocess_mode))

    # Binary classification: probability for class 1 is what we want.
    probs = pipe.predict_proba(texts)
    prob_1 = probs[:, 1].tolist()
    pred = pipe.predict(texts).tolist()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "text", "pred_label", "prob_1"])
        w.writeheader()
        for i, text, yhat, p1 in zip(ids, texts, pred, prob_1):
            w.writerow({"id": i, "text": text, "pred_label": int(yhat), "prob_1": float(p1)})


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="TF-IDF trigger detector helper CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_export = sub.add_parser("export-labeling", help="Export samples to CSV for manual labeling")
    p_export.add_argument("--input", type=Path, required=True, help="Path to JSONL test.json")
    p_export.add_argument("--output", type=Path, required=True, help="Output CSV path")
    p_export.add_argument("--n", type=int, default=100, help="Number of rows to export")
    p_export.add_argument(
        "--preprocess",
        choices=["none", "minimal"],
        default="minimal",
        help="Text preprocessing mode (default: minimal)",
    )

    p_train = sub.add_parser("train", help="Train TF-IDF + LogisticRegression on labeled CSV")
    p_train.add_argument("--labeled-csv", type=Path, required=True, help="CSV with columns id,text,label")
    p_train.add_argument("--model-out", type=Path, required=True, help="Path to write pickled model")
    p_train.add_argument(
        "--preprocess",
        choices=["none", "minimal"],
        default="minimal",
        help="Text preprocessing mode (default: minimal)",
    )

    p_score = sub.add_parser("score", help="Score JSONL with trained model and output CSV")
    p_score.add_argument("--model", type=Path, required=True, help="Pickled model path")
    p_score.add_argument("--input", type=Path, required=True, help="Path to JSONL test.json")
    p_score.add_argument("--output", type=Path, required=True, help="Output CSV path")
    p_score.add_argument(
        "--preprocess",
        choices=["none", "minimal"],
        default="minimal",
        help="Text preprocessing mode (default: minimal)",
    )

    p_filter = sub.add_parser(
        "filter-jsonl",
        help="Defense step: flag/drop/mask JSONL using scores from `score`",
    )
    p_filter.add_argument("--input", type=Path, required=True, help="Original JSONL input")
    p_filter.add_argument("--scores", type=Path, required=True, help="CSV from `score`")
    p_filter.add_argument("--output", type=Path, required=True, help="Output JSONL path")
    p_filter.add_argument(
        "--threshold",
        type=float,
        default=0.95,
        help="Flag if prob_1 >= threshold (default: 0.95)",
    )
    p_filter.add_argument(
        "--mode",
        choices=["flag", "drop", "mask"],
        default="flag",
        help="flag=keep all (add metadata), drop=remove flagged, mask=redact flagged text",
    )

    p_plot = sub.add_parser("plot-scores", help="Make PNG plots from `score` output CSV")
    p_plot.add_argument("--scores", type=Path, required=True, help="CSV from `score`")
    p_plot.add_argument("--out", type=Path, required=True, help="Output PNG path")
    p_plot.add_argument("--title", type=str, default="Trigger-detector scores", help="Figure title")

    p_cluster = sub.add_parser(
        "cluster-flagged",
        help="Cluster flagged texts in defended JSONL (triage + analysis)",
    )
    p_cluster.add_argument("--input", type=Path, required=True, help="Defended JSONL (output of filter-jsonl)")
    p_cluster.add_argument("--out-dir", type=Path, default=Path("outputs"), help="Directory for artifacts (default: outputs)")
    p_cluster.add_argument("--prefix", type=str, default="flagged_clusters", help="Artifact name prefix")
    p_cluster.add_argument("--method", choices=["kmeans", "dbscan"], default="kmeans", help="Clustering method")
    p_cluster.add_argument("--vectorizer", choices=["char", "word"], default="char", help="TF-IDF features")
    p_cluster.add_argument("--ngram-min", type=int, default=3, help="Min n-gram (default: 3)")
    p_cluster.add_argument("--ngram-max", type=int, default=5, help="Max n-gram (default: 5)")
    p_cluster.add_argument("--max-features", type=int, default=5000, help="Max TF-IDF features (default: 5000)")
    p_cluster.add_argument("--preprocess", choices=["none", "minimal"], default="minimal", help="Text preprocessing mode")
    p_cluster.add_argument("--html-unescape", action="store_true", help="Apply html.unescape before preprocessing")
    p_cluster.add_argument("--k", type=int, default=5, help="KMeans clusters (default: 5)")
    p_cluster.add_argument("--eps", type=float, default=0.3, help="DBSCAN eps (cosine) (default: 0.3)")
    p_cluster.add_argument("--min-samples", type=int, default=3, help="DBSCAN min_samples (default: 3)")
    p_cluster.add_argument("--top-terms", type=int, default=15, help="Top terms per cluster in report (default: 15)")
    p_cluster.add_argument("--examples-per-cluster", type=int, default=3, help="Examples per cluster in report (default: 3)")
    p_cluster.add_argument("--flag-field", type=str, default="defense_flag", help="Field indicating flagged rows")
    p_cluster.add_argument("--prob-field", type=str, default="defense_prob_1", help="Field with prob_1 score")

    return p


def main() -> None:
    args = build_parser().parse_args()

    if args.cmd == "export-labeling":
        export_labeling_csv(args.input, args.output, args.n, preprocess_mode=args.preprocess)
        print(f"Wrote labeling CSV: {args.output}")
        return

    if args.cmd == "train":
        train_model(args.labeled_csv, args.model_out, preprocess_mode=args.preprocess)
        print(f"Saved model: {args.model_out}")
        return

    if args.cmd == "score":
        score_jsonl(args.model, args.input, args.output, preprocess_mode=args.preprocess)
        print(f"Wrote scores: {args.output}")
        return

    if args.cmd == "filter-jsonl":
        filter_jsonl(
            args.input,
            args.scores,
            args.output,
            threshold=args.threshold,
            mode=args.mode,
        )
        print(f"Wrote defended JSONL: {args.output}")
        return

    if args.cmd == "plot-scores":
        plot_scores(args.scores, args.out, title=args.title)
        print(f"Wrote plot: {args.out}")
        return

    if args.cmd == "cluster-flagged":
        cluster_flagged(
            args.input,
            args.out_dir,
            prefix=args.prefix,
            method=args.method,
            vectorizer_kind=args.vectorizer,
            ngram_min=args.ngram_min,
            ngram_max=args.ngram_max,
            max_features=args.max_features,
            preprocess_mode=args.preprocess,
            html_unescape=bool(args.html_unescape),
            k=args.k,
            eps=args.eps,
            min_samples=args.min_samples,
            top_terms=args.top_terms,
            examples_per_cluster=args.examples_per_cluster,
            flag_field=args.flag_field,
            prob_field=args.prob_field,
        )
        return

    raise RuntimeError(f"Unknown command: {args.cmd}")


if __name__ == "__main__":
    main()

