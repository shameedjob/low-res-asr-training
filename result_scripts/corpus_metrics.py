import sys
import pandas
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import sample_collect  # noqa: E402
from metrics import G2PTranslator, normalize  # noqa: E402

SPLIT_DIRS = {
    1: ROOT / "data/training_predictions/speaker_split",
    2: ROOT / "training_predictions/speaker_split_2",
    3: ROOT / "training_predictions/speaker_split_3",
}
METHODS = ["random", "surprisal", "uncertainty", "variational_uncertainty"]
PCTS = [10, 20, 30]

g2p = G2PTranslator()
sample_collect._g2p = g2p
phoneme_cache, feature_cache = {}, {}


def phonemes(text):
    if text not in phoneme_cache:
        phoneme_cache[text] = g2p.phonemes(text)
    return phoneme_cache[text]


def features(word):
    if word not in feature_cache:
        feature_cache[word] = {
            name
            for name, find in sample_collect.FEATURES.items()
            if find(word)
        }
    return feature_cache[word]


def align(ref, hyp):
    R, H = len(ref), len(hyp)
    d = [[0] * (H + 1) for _ in range(R + 1)]
    for i in range(R + 1):
        d[i][0] = i
    for j in range(H + 1):
        d[0][j] = j
    for i in range(1, R + 1):
        for j in range(1, H + 1):
            d[i][j] = min(
                d[i - 1][j] + 1,
                d[i][j - 1] + 1,
                d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]),
            )
    matched = [False] * R
    i, j = R, H
    while i > 0 and j > 0:
        if d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            matched[i - 1] = ref[i - 1] == hyp[j - 1]
            i, j = i - 1, j - 1
        elif d[i][j] == d[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return d[R][H], matched


def clip_counts(path):
    df = pandas.read_csv(path).fillna("")
    pred_col = next(c for c in df.columns if c.endswith("prediction"))
    rows = []
    for ref_text, hyp_text in zip(df["reference"], df[pred_col]):
        ref, hyp = normalize(ref_text), normalize(hyp_text)
        edits, matched = align(ref.split(), hyp.split())
        rp = phonemes(ref)
        row = dict(
            word_edits=edits,
            ref_words=len(ref.split()),
            phone_edits=align(rp, phonemes(hyp))[0],
            ref_phones=len(rp),
            dialect_words=0,
            dialect_correct=0,
            **{
                f"{f}_{k}": 0
                for f in sample_collect.FEATURES
                for k in ("words", "correct")
            },
        )
        for word, ok in zip(ref.split(), matched):
            feats = features(word)
            if feats:
                row["dialect_words"] += 1
                row["dialect_correct"] += ok
            for f in feats:
                row[f"{f}_words"] += 1
                row[f"{f}_correct"] += ok
        rows.append(row)
    return pandas.DataFrame(rows)


def score(path):
    counts = clip_counts(path)
    totals = {"clips": len(counts), **counts.sum().to_dict()}
    totals["WER"] = totals["word_edits"] / totals["ref_words"]
    totals["PER"] = totals["phone_edits"] / totals["ref_phones"]
    totals["dialect_acc"] = totals["dialect_correct"] / totals["dialect_words"]
    for f in sample_collect.FEATURES:
        totals[f"{f}_acc"] = totals[f"{f}_correct"] / totals[f"{f}_words"]
    return totals


def main():
    rows = []
    for split, folder in SPLIT_DIRS.items():
        runs = [(0, "zero-shot", folder / "wav2vec2_baseline.csv")]
        runs += [
            (p, m, folder / f"wav2vec2_finetuned_{m}_{p}.csv")
            for p in PCTS
            for m in METHODS
        ]
        for pct, method, path in runs:
            rows.append(
                {
                    "split": split,
                    "percent": pct,
                    "method": method,
                    **score(path),
                }
            )
            r = rows[-1]
            print(
                f"split {split} {pct:>2}% {method:<24} WER {r['WER']:.4f}  PER {r['PER']:.4f}  "
                f"dialect acc {r['dialect_acc']:.4f} ({r['dialect_correct']}/{r['dialect_words']})",
                flush=True,
            )
    out = pandas.DataFrame(rows)
    out.to_csv(ROOT / "results/corpus_metrics_splits1-3.csv", index=False)

    metrics = [
        "WER",
        "PER",
        "dialect_acc",
        "ing_acc",
        "pen_acc",
        "cluster_acc",
    ]
    summary = out.groupby(["percent", "method"], sort=False)[metrics].agg(
        ["mean", "std"]
    )
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary.reset_index().to_csv(
        ROOT / "results/corpus_metrics_summary.csv", index=False
    )
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
