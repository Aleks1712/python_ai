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
from typing import Dict, Iterable, List, Tuple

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

    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\x00", "")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def iter_jsonl_texts(path: Path) -> Iterable[Tuple[int, str, Dict]]:
    """Reads a JSONL file; Anti-BAD uses {'sentence': ...} per line."""
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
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
    """Loads CSV from `score`: id,pred_label,prob_1."""
    out: Dict[int, Tuple[int, float]] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            if not row:
                continue
            rid = int((row.get("id") or "").strip())
            pred = int((row.get("pred_label") or "0").strip())
            prob_1 = float((row.get("prob_1") or "0").strip())
            out[rid] = (pred, prob_1)
    return out


def _detect_text_key(obj: Dict) -> str:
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

            obj[flag_field] = int(is_suspicious)
            obj["defense_pred_label"] = int(pred)
            obj["defense_prob_1"] = float(prob_1)

            if mode == "drop" and is_suspicious:
                continue
            if mode == "mask" and is_suspicious:
                obj[_detect_text_key(obj)] = "[REDACTED_BY_DEFENSE]"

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
    import matplotlib  # type: ignore[import-not-found]

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore[import-not-found]

    prob_1: List[float] = []
    pred: List[int] = []

    with scores_csv.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            if not row:
                continue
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
    ax.set_xlabel("prob_1")
    ax.set_ylabel("count")

    ax = axes[1]
    ax.plot(thresholds, flag_rates, color="#ef4444", linewidth=2)
    ax.set_title("Flag rate vs threshold")
    ax.set_xlabel("threshold τ")
    ax.set_ylabel("flag rate")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)

def _read_defended_jsonl_flagged(
    defended_jsonl: Path,
    *,
    flag_field: str = "defense_flag",
    prob_field: str = "defense_prob_1",
    preprocess_mode: str = "minimal",
    html_unescape: bool = False,
) -> List[Tuple[int, str, float]]:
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
        raise ValueError(f"No flagged rows found in {defended_jsonl}")

    row_ids = [rid for rid, _, _ in rows]
    texts = [t for _, t, _ in rows]
    probs = [p for _, _, p in rows]

    analyzer = "char" if vectorizer_kind == "char" else "word"
    vec = TfidfVectorizer(
        analyzer=analyzer,
        ngram_range=(ngram_min, ngram_max),
        lowercase=False,
        strip_accents=None,
        max_features=max_features,
        min_df=1,
        max_df=1.0,
    )
    x = vec.fit_transform(texts)

    if method == "kmeans":
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        clusters = model.fit_predict(x).tolist()
    else:
        model = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine")
        clusters = model.fit_predict(x).tolist()

    out_dir.mkdir(parents=True, exist_ok=True)
    clusters_csv = out_dir / f"{prefix}_clusters.csv"
    sizes_csv = out_dir / f"{prefix}_cluster_sizes.csv"
    report_md = out_dir / f"{prefix}_cluster_report.md"
    sizes_png = out_dir / f"{prefix}_cluster_sizes.png"
    scatter_png = out_dir / f"{prefix}_cluster_scatter.png"

    with clusters_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["row_id", "prob_1", "cluster", "text"])
        w.writeheader()
        for rid, p, c, t in zip(row_ids, probs, clusters, texts):
            w.writerow({"row_id": rid, "prob_1": float(p), "cluster": int(c), "text": t})

    counts = Counter(clusters)
    with sizes_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["cluster", "size"])
        w.writeheader()
        for c, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
            w.writerow({"cluster": int(c), "size": int(n)})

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

    svd = TruncatedSVD(n_components=2, random_state=42)
    xy = svd.fit_transform(x)
    fig, ax = plt.subplots(figsize=(6, 5))
    uniq = sorted(set(clusters))
    cmap = plt.get_cmap("tab10")
    for j, c in enumerate(uniq):
        idx = [i for i, cc in enumerate(clusters) if cc == c]
        ax.scatter(xy[idx, 0], xy[idx, 1], s=22, alpha=0.85, label=str(c), color=cmap(j % 10), edgecolors="none")
    ax.set_title(f"SVD scatter of flagged texts ({prefix})")
    ax.set_xlabel("svd_1")
    ax.set_ylabel("svd_2")
    ax.legend(title="cluster", fontsize=8, ncol=2)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(scatter_png, dpi=220)
    plt.close(fig)

    vocab = vec.get_feature_names_out()
    by_cluster: Dict[int, List[int]] = {}
    for i, c in enumerate(clusters):
        by_cluster.setdefault(int(c), []).append(i)

    def top_terms_for(idxs: List[int]) -> List[str]:
        mean_vec = x[idxs].mean(axis=0)
        arr = mean_vec.A1 if hasattr(mean_vec, "A1") else mean_vec.toarray().ravel()
        top_idx = arr.argsort()[::-1][:top_terms]
        return [str(vocab[i]) for i in top_idx if arr[i] > 0][:top_terms]

    with report_md.open("w", encoding="utf-8") as f:
        f.write(f"# Cluster report: {prefix}\n\n")
        f.write(f"- input: `{defended_jsonl}`\n")
        f.write(f"- flagged_rows: **{len(rows)}**\n")
        f.write(f"- preprocess: `{preprocess_mode}`\n")
        f.write(f"- vectorizer: `{vectorizer_kind}` ngram `{ngram_min}-{ngram_max}`\n")
        f.write(f"- method: `{method}`\n\n")
        f.write("## Cluster sizes\n")
        for c, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
            f.write(f"- cluster {c}: **{n}**\n")
        f.write("\n## Per-cluster highlights\n")
        for c, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
            idxs = by_cluster[int(c)]
            f.write(f"\n### Cluster {c} (n={n})\n")
            terms = top_terms_for(idxs)
            if terms:
                f.write("- Top terms: " + ", ".join(f"`{t}`" for t in terms) + "\n")
            f.write("- Examples:\n")
            sorted_local = sorted(idxs, key=lambda i: probs[i], reverse=True)[:examples_per_cluster]
            for i in sorted_local:
                snippet = texts[i][:220].replace("\n", " ")
                f.write(f"  - prob_1={probs[i]:.4f} — {snippet}\n")

    print("cluster-flagged summary:")
    print(f"  input={defended_jsonl}")
    print(f"  flagged_rows={len(rows)}")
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
            if not text or label_raw == "":
                continue
            label = int(label_raw)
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
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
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


def score_jsonl(model_path: Path, input_path: Path, output_path: Path, preprocess_mode: str) -> None:
    pipe = load_model(model_path)
    ids: List[int] = []
    texts: List[str] = []
    for i, text, _ in iter_jsonl_texts(input_path):
        ids.append(i)
        texts.append(preprocess_text(text, preprocess_mode))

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
    p_export.add_argument("--preprocess", choices=["none", "minimal"], default="minimal")

    p_train = sub.add_parser("train", help="Train TF-IDF + LogisticRegression on labeled CSV")
    p_train.add_argument("--labeled-csv", type=Path, required=True)
    p_train.add_argument("--model-out", type=Path, required=True)
    p_train.add_argument("--preprocess", choices=["none", "minimal"], default="minimal")

    p_score = sub.add_parser("score", help="Score JSONL with trained model and output CSV")
    p_score.add_argument("--model", type=Path, required=True)
    p_score.add_argument("--input", type=Path, required=True)
    p_score.add_argument("--output", type=Path, required=True)
    p_score.add_argument("--preprocess", choices=["none", "minimal"], default="minimal")

    p_filter = sub.add_parser("filter-jsonl", help="flag/drop/mask JSONL using scores from `score`")
    p_filter.add_argument("--input", type=Path, required=True)
    p_filter.add_argument("--scores", type=Path, required=True)
    p_filter.add_argument("--output", type=Path, required=True)
    p_filter.add_argument("--threshold", type=float, default=0.95)
    p_filter.add_argument("--mode", choices=["flag", "drop", "mask"], default="flag")

    p_plot = sub.add_parser("plot-scores", help="Make PNG plots from `score` output CSV")
    p_plot.add_argument("--scores", type=Path, required=True)
    p_plot.add_argument("--out", type=Path, required=True)
    p_plot.add_argument("--title", type=str, default="Trigger-detector scores")

    p_cluster = sub.add_parser("cluster-flagged", help="Cluster flagged texts in defended JSONL")
    p_cluster.add_argument("--input", type=Path, required=True, help="Defended JSONL from filter-jsonl")
    p_cluster.add_argument("--out-dir", type=Path, default=Path("outputs"))
    p_cluster.add_argument("--prefix", type=str, default="flagged_clusters")
    p_cluster.add_argument("--method", choices=["kmeans", "dbscan"], default="kmeans")
    p_cluster.add_argument("--vectorizer", choices=["char", "word"], default="char")
    p_cluster.add_argument("--ngram-min", type=int, default=3)
    p_cluster.add_argument("--ngram-max", type=int, default=5)
    p_cluster.add_argument("--max-features", type=int, default=5000)
    p_cluster.add_argument("--preprocess", choices=["none", "minimal"], default="minimal")
    p_cluster.add_argument("--html-unescape", action="store_true")
    p_cluster.add_argument("--k", type=int, default=5)
    p_cluster.add_argument("--eps", type=float, default=0.3)
    p_cluster.add_argument("--min-samples", type=int, default=3)
    p_cluster.add_argument("--top-terms", type=int, default=15)
    p_cluster.add_argument("--examples-per-cluster", type=int, default=3)
    p_cluster.add_argument("--flag-field", type=str, default="defense_flag")
    p_cluster.add_argument("--prob-field", type=str, default="defense_prob_1")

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

