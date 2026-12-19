"""Tokenize a text file with the pack's tokenizer (as Strata's server does): tok.py TEXT N OUT -> first N ids, comma-separated."""
import json, sys
from pathlib import Path
CTRL = Path.home() / ".local/share/strata/components/control/0.1.75.0"
sys.path.insert(0, str(CTRL / "tools"))
import strata_tokenizer as ST
tp = Path.home() / "Documents/Strata/packs/qwen4-35b-a3b-swift-iq3_xxs/tokenizer"
vocab = json.loads((tp / "vocab.json").read_text(encoding="utf-8"))
tokens = [None] * len(vocab)
for t, i in vocab.items():
    tokens[i] = t
tcfg = json.loads((tp / "tokenizer.json").read_text(encoding="utf-8"))
tok = ST.Tokenizer(tokens, (tp / "merges.txt").read_text(encoding="utf-8").split("\n"), json.loads((tp / "token_type.json").read_text()),
                   tcfg.get("pre") or "qwen35", tcfg.get("special_ids") or None, normalizer=tcfg.get("normalizer"))
ids = tok.encode(open(sys.argv[1], encoding="utf-8", errors="replace").read())[: int(sys.argv[2])]
open(sys.argv[3], "w").write(",".join(map(str, ids)))
print(len(ids), "tokens")
