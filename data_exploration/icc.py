from scipy import stats


def icc_per_speaker(df, wer_col):
    groups = [rows[wer_col] for _, rows in df.groupby("speaker")]
    sizes = [len(g) for g in groups]
    k, n = len(groups), sum(sizes)
    n0 = (n - sum(s**2 for s in sizes) / n) / (k - 1)

    F, p = stats.f_oneway(*groups)
    to_icc = lambda f: (f - 1) / (f - 1 + n0)
    low = to_icc(F / stats.f.ppf(0.975, k - 1, n - k))
    high = to_icc(F / stats.f.ppf(0.025, k - 1, n - k))
    return to_icc(F), low, high, F, p
