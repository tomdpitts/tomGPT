import re
from collections import Counter

TOKEN_RE = re.compile(r"""
    \r\n|\n|\r
  | \w+
  | [^\w\s]
  | \t
  | [ ]
""", re.VERBOSE)

def build_vocab_from_text(text):
    toks = TOKEN_RE.findall(text)
    freq = Counter(toks)
    vocab = [t for t,_ in freq.most_common()]  # or sorted(freq)
    stoi = {t:i for i,t in enumerate(vocab)}
    itos = {i:t for i,t in enumerate(vocab)}
    return vocab, stoi, itos