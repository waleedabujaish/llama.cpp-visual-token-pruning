"""Soft VQA accuracy (VQAv2/TextVQA conventions), dependency-free.

Moved verbatim out of textvqa_sim.py on 2026-11-15 so that the llama.cpp
accuracy harnesses (textvqa_llamacpp.py, textvqa_keep_sweep.py,
textvqa_cpu_gpu_parity.py) no longer import torch just to score answers.
The code below is unchanged; textvqa_sim.py re-imports it, so every
script scores with the same functions as before.
"""

import re

# ---------------- VQA answer normalization (VQAv2 eval conventions) ----------
CONTRACTIONS = {"aint": "ain't", "arent": "aren't", "cant": "can't", "couldve": "could've",
    "couldnt": "couldn't", "didnt": "didn't", "doesnt": "doesn't", "dont": "don't",
    "hadnt": "hadn't", "hasnt": "hasn't", "havent": "haven't", "hed": "he'd",
    "hes": "he's", "im": "i'm", "isnt": "isn't", "itd": "it'd", "itll": "it'll",
    "its": "it's", "lets": "let's", "shes": "she's", "shouldve": "should've",
    "shouldnt": "shouldn't", "thats": "that's", "theres": "there's", "theyd": "they'd",
    "theyll": "they'll", "theyre": "they're", "theyve": "they've", "wasnt": "wasn't",
    "werent": "weren't", "whats": "what's", "wheres": "where's", "wholl": "who'll",
    "whos": "who's", "wont": "won't", "wouldve": "would've", "wouldnt": "wouldn't",
    "youd": "you'd", "youll": "you'll", "youre": "you're", "youve": "you've"}
NUM_MAP = {"none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
           "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
ARTICLES = {"a", "an", "the"}
PUNCT = re.compile(r"[;/\[\]\"{}()=+\\_\-><@`,?!.']")


def vqa_normalize(ans: str) -> str:
    ans = ans.lower().strip()
    ans = PUNCT.sub("", ans)
    words = []
    for w in ans.split():
        w = NUM_MAP.get(w, w)
        w = CONTRACTIONS.get(w, w)
        if w not in ARTICLES:
            words.append(w)
    return " ".join(words)


def vqa_accuracy(pred: str, answers: list) -> float:
    # official VQAv2/TextVQA form: leave-one-out average over the 10 answers
    pred_n = vqa_normalize(pred)
    ans_n = [vqa_normalize(a) for a in answers]
    accs = [min(1.0, sum(o == pred_n for o in (ans_n[:i] + ans_n[i + 1:])) / 3.0)
            for i in range(len(ans_n))]
    return float(sum(accs) / len(accs)) if accs else 0.0
