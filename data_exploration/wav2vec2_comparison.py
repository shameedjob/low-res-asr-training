import pandas

import paths
from data_exploration.icc import icc_per_speaker
from metrics import G2PTranslator, normalize, wer

PREDICTIONS = paths.DATA / "training_predictions"
CLIPS_CSV = paths.RESULTS / "wav2vec2_comparison_clips.csv"

clips = pandas.read_csv(paths.TRAINING_SETS / "eval.csv")[
    ["audio_file_path", "ground_truth_transcript"]
]
clips = clips.rename(columns={"ground_truth_transcript": "reference"})
clips.insert(
    0,
    "speaker",
    clips["audio_file_path"].str.extract(
        r"/([A-Z]+_se\d_ag\d_[fmn]_\d+)_\d+_\d+_\d+\.\w+$", expand=False
    ),
)

references = clips["reference"].map(normalize)
valid = clips["speaker"].notna() & (references != "")

g2p = G2PTranslator()
models = []
for path in sorted(PREDICTIONS.glob("wav2vec2_*.csv")):
    if path.stem.endswith("_eval_log"):
        continue
    df = pandas.read_csv(path, keep_default_na=False)
    if not df["reference"].equals(clips["reference"]):
        raise ValueError(
            f"{path.name} does not line up with eval.csv, so its speakers are unknown"
        )
    pred_col = next(c for c in df.columns if c.endswith("prediction"))
    model = path.stem.removeprefix("wav2vec2_").removeprefix("finetuned_")
    predictions = df[pred_col].map(normalize)
    clips[f"{model}_wer"] = [
        wer(r, p) for r, p in zip(references, predictions)
    ]
    clips[f"{model}_per"] = [
        g2p.per(r, p) for r, p in zip(references, predictions)
    ]
    models.append(model)

clips = clips[valid]

print(
    f"{len(clips)} of {len(valid)} clips valid, {clips['speaker'].nunique()} speakers"
)
for metric in ["wer", "per"]:
    summary = []
    for model in models:
        col = f"{model}_{metric}"
        icc, low, high, F, p = icc_per_speaker(clips, col)
        summary.append(
            {
                "model": model,
                metric: clips[col].mean(),
                "icc": icc,
                "icc_low": low,
                "icc_high": high,
                "p": p,
            }
        )
    summary = pandas.DataFrame(summary)

    for sort_col, title in [
        (metric, f"Ranked by {metric.upper()} (lowest first)"),
        (
            "icc",
            f"Ranked by {metric.upper()} ICC (lowest first = errors least tied to the speaker)",
        ),
    ]:
        ranked = summary.sort_values(sort_col, ignore_index=True)
        ranked.index += 1
        print(f"\n{title}")
        print(
            ranked.to_string(
                float_format="{:.3f}".format, formatters={"p": "{:.1e}".format}
            )
        )

clips.insert(3, "mean_wer", clips[[f"{m}_wer" for m in models]].mean(axis=1))
clips.insert(4, "mean_per", clips[[f"{m}_per" for m in models]].mean(axis=1))
clips.sort_values("mean_wer", ascending=False).to_csv(
    CLIPS_CSV, index=False, float_format="%.4f"
)
print("\nwrote", CLIPS_CSV)
