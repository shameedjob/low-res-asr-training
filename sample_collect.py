import re
from collections import Counter

import pandas

from metrics import G2PTranslator, normalize

ING = re.compile(r"\b\w+ing\b")
DROPPED_ING = re.compile(r"(?<![\w'])\w+[^\Wa]in(?![\w])")
PEN = re.compile(r"\b(EH|IH)[12] [NM]\b")
PEN_STOP = {"i'm", "im", "mm", "mmm", "hm", "hmm", "m", "n"}
FINAL_CLUSTER = re.compile(r"(?:^| )[A-Z]+ [A-Z]+$")

MIN_WORDS = 10
Z_CLIP = 3

_g2p = None
word_phones = {}


def phones(word):
    global _g2p
    if word not in word_phones:
        if _g2p is None:
            _g2p = G2PTranslator()
        word_phones[word] = " ".join(_g2p.phonemes(word))
    return word_phones[word]


def pen_words(text):
    return [
        w
        for w in normalize(text).split()
        if w not in PEN_STOP and PEN.search(phones(w))
    ]


def cluster_words(text):
    return [
        w for w in normalize(text).split() if FINAL_CLUSTER.search(phones(w))
    ]


def syllables(word):
    return len(re.findall(r"\d", phones(word)))


def ing_words(text):
    return [w for w in ING.findall(normalize(text)) if syllables(w) > 1]


def dropped_ing_words(text):
    found = []
    for w in DROPPED_ING.findall(normalize(text)):
        if syllables(w + "g") > 1 and w + "g" in _g2p.g2p.cmu:
            found.append(w)
    return found


FEATURES = {"ing": ing_words, "pen": pen_words, "cluster": cluster_words}

ENV_LETTERS = {
    "ing": re.compile(r"ing\b|in\b"),
    "pen": re.compile(r"[aeiouy]+[nm]+"),
    "cluster": re.compile(r"[^aeiouy]+(?:e[sd]?)?$"),
}


def env_letters(word, feature):
    spans = [
        range(*m.span()) for m in ENV_LETTERS[feature].finditer(word)
    ] or [range(len(word))]
    return [i for span in spans for i in span]


def eval_mask(transcripts, eval_csv):
    eval_refs = set(pandas.read_csv(eval_csv).reference.fillna(""))
    return (
        pandas.Series(transcripts)
        .fillna("")
        .map(lambda t: re.sub(r"<.*?>", "", t).strip())
        .isin(eval_refs)
    )


def zscore(x, z_clip=Z_CLIP):
    return ((x - x.mean()) / x.std()).clip(-z_clip, z_clip)


def diversity_scores(texts, min_words=MIN_WORDS, z_clip=Z_CLIP, verbose=True):
    texts = pandas.Series(texts).fillna("").astype(str)
    n_words = texts.map(lambda t: len(normalize(t).split()))
    scored = n_words >= min_words

    zs = []
    for name, find in FEATURES.items():
        sites = texts.map(find)
        rate = (sites.map(len) / n_words).where(scored)
        zs.append(zscore(rate, z_clip))
        if verbose:
            top = Counter(
                w for words in sites[scored] for w in words
            ).most_common(10)
            print(
                f"{name}: {(rate > 0).sum()} scored rows with a site, mean {100 * rate.mean():.2f} "
                f"(SD {100 * rate.std():.2f}) sites per 100 words; top words: {top}"
            )
    if verbose:
        print(
            f"rows: {len(texts)}, scored (>= {min_words} words): {scored.sum()}"
        )
    return (
        pandas.concat(zs, axis=1)
        .mean(axis=1, skipna=False)
        .fillna(0.0)
        .rename("diversity")
    )
