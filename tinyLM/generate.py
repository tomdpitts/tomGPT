# generate.py
import json, re, torch
from model import GPTLanguageModel

torch.manual_seed(1337)        # fixed random seed

device = 'cuda' if torch.cuda.is_available() else ('mps' if hasattr(torch.backends,"mps") and torch.backends.mps.is_available() else 'cpu')

# load vocab/tokenizer
voc = json.load(open("ckpts/vocab.json","r",encoding="utf-8"))
vocab = voc["vocab"]; TOKEN_RE = re.compile(voc["token_pattern"], re.VERBOSE)
stoi = {t:i for i,t in enumerate(vocab)}; itos = {i:t for i,t in enumerate(vocab)}
encode = lambda s: [stoi[t] for t in TOKEN_RE.findall(s)]
decode = lambda ids: ''.join(itos[i] for i in ids)

# rebuild model + load weights
ckpt = torch.load("ckpts/tinyLM.pt", map_location=device)
cfg = ckpt["config"]
m = GPTLanguageModel(cfg["vocab_size"], cfg["n_embd"], cfg["n_head"], cfg["n_layer"], cfg["block_size"], cfg["dropout"]).to(device)
m.load_state_dict(ckpt["model_state"]); m.eval()

@torch.no_grad()
def generate_text(prompt="\n", max_new_tokens=400):
    ctx = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
    out = m.generate(ctx, max_new_tokens=max_new_tokens, temperature=1.0)  # greedy decode

    return decode(out[0].tolist())

print(generate_text("\n", 400))