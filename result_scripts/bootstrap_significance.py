"""
[LLM Generated]
Paired speaker-level bootstrap (Bisani & Ney, 2004; Liu & Peng, 2020): each selection method vs random, and
variational uncertainty and surprisal vs uncertainty, for every split, size and metric separately.

Each resample draws the eval speakers with replacement, keeps all of a drawn speaker's clips, and recomputes the
corpus-level metric for both models on the same draw, so the test is paired and within-speaker correlation is
kept. Splits 1-3 are tested on their own (13 speakers each) and pooled ("all"): the pooled draw takes 13 speakers
from each split's own eval set (stratified by split; no speaker is in two eval sets) and sums over all three.

    python result_scripts/bootstrap_significance.py [--resamples 10000] [--seed 0] [--recount]

Writes results/bootstrap_comparisons.csv. Per-clip counts are cached in results/clip_counts_splits1-3.csv;
--recount rebuilds them from the prediction files. p-values are not corrected for multiple comparisons.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas

sys.path.insert(0, str(Path(__file__).resolve().parent))
from corpus_metrics import (
    METHODS,
    PCTS,
    ROOT,
    SPLIT_DIRS,
    clip_counts,
)  # noqa: E402

EVAL_SETS = {
    1: ROOT / "data/training_sets_speaker_split/eval.csv",
    2: ROOT / "data/training_sets_speaker_split_2/eval.csv",
    3: ROOT / "data/training_sets_speaker_split_3/eval.csv",
}
COUNTS_CSV = ROOT / "results/clip_counts_splits1-3.csv"
OUT_CSV = ROOT / "results/bootstrap_comparisons.csv"
# (method, baseline): diff = method - baseline
COMPARISONS = [(m, "random") for m in METHODS[1:]] + [
    ("variational_uncertainty", "uncertainty"),
    ("surprisal", "uncertainty"),
]
SPEAKER = r"/([A-Z]{3}_se\d_ag\d_[mf]_\d+)_"
# metric: (errors or correct column, total column, lower is better)
METRICS = {
    "WER": ("word_edits", "ref_words", True),
    "PER": ("phone_edits", "ref_phones", True),
    "dialect_acc": ("dialect_correct", "dialect_words", False),
}


def build_counts():
    frames = []
    for split, folder in SPLIT_DIRS.items():
        ev = pandas.read_csv(EVAL_SETS[split])
        speakers = ev["audio_file_path"].str.extract(SPEAKER)[0]
        assert speakers.notna().all()
        runs = [(0, "zero-shot", folder / "wav2vec2_baseline.csv")]
        runs += [
            (p, m, folder / f"wav2vec2_finetuned_{m}_{p}.csv")
            for p in PCTS
            for m in METHODS
        ]
        for pct, method, path in runs:
            refs = pandas.read_csv(path)["reference"].fillna("").astype(str)
            assert (
                refs.values
                == ev["ground_truth_transcript"].fillna("").astype(str).values
            ).all(), path
            counts = clip_counts(path)
            counts.insert(0, "speaker", speakers.values)
            counts.insert(0, "method", method)
            counts.insert(0, "percent", pct)
            counts.insert(0, "split", split)
            frames.append(counts)
            print(f"counted split {split} {pct}% {method}", flush=True)
    out = pandas.concat(frames, ignore_index=True)
    out.to_csv(COUNTS_CSV, index=False)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resamples", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--recount", action="store_true")
    args = ap.parse_args()

    counts = (
        build_counts()
        if args.recount or not COUNTS_CSV.exists()
        else pandas.read_csv(COUNTS_CSV)
    )
    cols = sorted({c for num, den, _ in METRICS.values() for c in (num, den)})
    by_speaker = counts.groupby(["split", "percent", "method", "speaker"])[
        cols
    ].sum()

    rng = np.random.default_rng(args.seed)
    B = args.resamples
    speakers = {
        s: sorted(counts.loc[counts.split == s, "speaker"].unique())
        for s in SPLIT_DIRS
    }
    # resample weights: how many times each speaker is drawn; one draw per split, shared by every comparison
    weights = {
        s: rng.multinomial(len(spk), np.full(len(spk), 1 / len(spk)), size=B)
        for s, spk in speakers.items()
    }
    groups = {**{str(s): [s] for s in SPLIT_DIRS}, "all": list(SPLIT_DIRS)}

    def totals(splits, pct, method, col):
        """Observed total and the B bootstrap totals of col, summed over the given splits."""
        obs, boot = 0.0, np.zeros(B)
        for s in splits:
            x = (
                by_speaker.loc[(s, pct, method)]
                .reindex(speakers[s])[col]
                .to_numpy(float)
            )
            obs += x.sum()
            boot += weights[s] @ x
        return obs, boot

    rows = []
    for group, splits in groups.items():
        for metric, (num, den, lower_better) in METRICS.items():
            for method, base in COMPARISONS:
                for pct in PCTS:
                    stat = {}
                    for m in (base, method):
                        n_obs, n_boot = totals(splits, pct, m, num)
                        d_obs, d_boot = totals(splits, pct, m, den)
                        stat[m] = (n_obs / d_obs, n_boot / d_boot)
                    diff = stat[method][0] - stat[base][0]
                    boot = stat[method][1] - stat[base][1]
                    better = boot < 0 if lower_better else boot > 0
                    p = min(
                        1.0,
                        2
                        * min(
                            ((boot <= 0).sum() + 1) / (B + 1),
                            ((boot >= 0).sum() + 1) / (B + 1),
                        ),
                    )
                    rows.append(
                        dict(
                            group=group,
                            metric=metric,
                            method=method,
                            baseline=base,
                            percent=pct,
                            method_value=stat[method][0],
                            baseline_value=stat[base][0],
                            diff=diff,
                            rel_change=diff / stat[base][0],
                            ci_low=np.percentile(boot, 2.5),
                            ci_high=np.percentile(boot, 97.5),
                            prob_better=better.mean(),
                            p=p,
                        )
                    )
    out = pandas.DataFrame(rows)
    out["significant"] = (
        out["p"] < 0.05
    )  # uncorrected, as is standard in ACL work
    out.to_csv(OUT_CSV, index=False)

    show = out.assign(
        diff_pts=(100 * out["diff"]).round(2),
        ci_pts=[
            f"[{100 * lo:+.2f}, {100 * hi:+.2f}]"
            for lo, hi in zip(out.ci_low, out.ci_high)
        ],
    )[
        [
            "group",
            "metric",
            "method",
            "baseline",
            "percent",
            "diff_pts",
            "ci_pts",
            "prob_better",
            "p",
            "significant",
        ]
    ]
    print(
        f"{B} speaker-level paired bootstrap resamples; diff = method - baseline, in percentage points"
    )
    print(show.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
