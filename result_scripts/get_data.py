import argparse
import json
from pathlib import Path

import pandas

import metrics

METRICS = ("per", "soft_per", "wer", "cer")


def score(
    path,
    translator,
    ref_col,
    pred_col=None,
    contains=None,
    normalize=False,
    save=False,
    return_rows=False,
):
    df = pandas.read_csv(path)
    if pred_col is None:
        pred_col = next(c for c in df.columns if c.endswith("prediction"))
    if contains:
        df = df[
            df[ref_col].str.contains(
                contains, case=False, regex=False, na=False
            )
        ]
    print(path, "rows:", len(df))
    if normalize:
        df[ref_col] = df[ref_col].map(metrics.normalize)
        df[pred_col] = df[pred_col].map(metrics.normalize)

    df["per"] = df.apply(
        lambda x: translator.per(x[ref_col], x[pred_col]), axis=1
    )
    df["soft_per"] = df.apply(
        lambda x: translator.soft_per(x[ref_col], x[pred_col]), axis=1
    )
    df["wer"] = df.apply(
        lambda x: metrics.wer(x[ref_col], x[pred_col]), axis=1
    )
    df["cer"] = df.apply(
        lambda x: metrics.cer(x[ref_col], x[pred_col]), axis=1
    )
    if save:
        out = Path(path).with_name(Path(path).stem + "_scored.csv")
        df.to_csv(out, index=False)
        print("wrote", out)
    summary = {
        "file": str(path),
        "rows": len(df),
        **{m: df[m].mean() for m in METRICS},
    }
    return (summary, df) if return_rows else summary


def main():
    # LLM Generated
    parser = argparse.ArgumentParser(
        description="Score and compare baseline vs. finetuned transcriptions (PER/soft PER/WER/CER)."
    )
    parser.add_argument("baseline", help="CSV of baseline predictions")
    parser.add_argument("finetuned", help="CSV of finetuned predictions")
    parser.add_argument(
        "--contains",
        help="only score rows whose reference contains this substring (case-insensitive)",
    )
    parser.add_argument(
        "--ref-col",
        default="reference",
        help="reference column name (default: reference)",
    )
    parser.add_argument(
        "--pred-col",
        help="prediction column name (default: first column ending in 'prediction')",
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="lowercase and strip punctuation from references and predictions before scoring",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="write <input>_scored.csv next to each input",
    )
    parser.add_argument(
        "--json",
        metavar="PATH",
        help="write summary metrics to this JSON file",
    )
    args = parser.parse_args()
    # /LLM Generated

    translator = metrics.G2PTranslator()
    kwargs = dict(
        ref_col=args.ref_col,
        pred_col=args.pred_col,
        contains=args.contains,
        normalize=args.normalize,
        save=args.save,
    )
    baseline = score(args.baseline, translator, **kwargs)
    finetuned = score(args.finetuned, translator, **kwargs)

    change_pct = {
        m: (finetuned[m] - baseline[m]) / baseline[m] * 100 for m in METRICS
    }

    print(f"{'':10}{'baseline':>10}{'finetuned':>10}{'change':>10}")
    for m in METRICS:
        print(
            f"{m.upper():10}{baseline[m]:10.4f}{finetuned[m]:10.4f}{change_pct[m]:+9.1f}%"
        )
    print(
        f"{'PER/WER':10}{baseline['per'] / baseline['wer']:10.4f}{finetuned['per'] / finetuned['wer']:10.4f}"
    )

    if args.json:
        summary = {
            "filter": args.contains,
            "normalized": args.normalize,
            "baseline": baseline,
            "finetuned": finetuned,
            "change_pct": change_pct,
        }
        with open(args.json, "w") as f:
            json.dump(summary, f, indent=2)
        print("wrote", args.json)


if __name__ == "__main__":
    main()
