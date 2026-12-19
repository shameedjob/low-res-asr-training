from scipy.stats import spearmanr, kendalltau
import pandas

files = [
    "random.csv",
    "surprisal.csv",
    "uncertainty.csv",
    "variational_uncertainty.csv",
]

for i, f_1 in enumerate(files):
    for f_2 in files[1 + i :]:
        fi = [f_1, f_2]
        f_list = [list(pandas.read_csv(f)["audio_file_path"]) for f in fi]
        ra, rb = ([f_list[0].index(i) for i in f_l] for f_l in f_list)
        stats = spearmanr(ra, rb)
        print(f_1, f_2, "Spearman", stats.statistic, stats.pvalue)
