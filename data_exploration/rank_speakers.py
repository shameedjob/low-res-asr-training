import pandas
import paths
import re
from data_exploration.icc import icc_per_speaker

df = pandas.read_csv(paths.DATA / "zero_shot_full_scored.csv")
df["speaker"] = df["audio_file_path"].str.extract(
    r"/([A-Z]+_se\d_ag\d_[fmn]_\d+)_\d+_\d+_\d+\.\w+$", expand=False
)
mean_wer = df["wav2vec2_wer"].mean()
std_wer = df["wav2vec2_wer"].std()
population = len(df)

for speaker, rows in df.groupby("speaker"):
    mean_speaker = rows["wav2vec2_wer"].mean()
    z_speaker = (mean_speaker - mean_wer) / (std_wer / (len(rows) ** 0.5))
    print(speaker, "Z-SCORE", z_speaker)


for col in ["wav2vec2_wer", "whisper_wer", "nemo_wer"]:
    icc, low, high, F, p = icc_per_speaker(df, col)
    print(
        f"{col:14} ICC={icc:.3f}  95% CI [{low:.3f}, {high:.3f}]  F={F:.1f}  p={p:.2g}"
    )
