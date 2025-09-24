# train.py
import json, os, torch
import time
from tokenizer import build_vocab_from_text, TOKEN_RE  # your regex + helpers
from model import GPTLanguageModel

torch.manual_seed(1337)


text = open("data/input.txt","r",encoding="utf-8").read()
vocab, stoi, itos = build_vocab_from_text(text)  # returns ordered vocab and maps
vocab_size = len(vocab)

# hyperparams
batch_size = 16
block_size = 128
max_iters = 60000
eval_interval = 100
learning_rate = 3e-4
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 200
n_embd = 512
n_head = 32
n_layer = 16
dropout = 0.2


# data ids (token-level)
encode = lambda s: [stoi[t] for t in TOKEN_RE.findall(s)]
ids = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9*len(ids)); train, val = ids[:n], ids[n:]

def get_batch(split, bs=batch_size, T=block_size):
    data = train if split=="train" else val
    ix = torch.randint(len(data)-T, (bs,))
    x = torch.stack([data[i:i+T] for i in ix]).to(device)
    y = torch.stack([data[i+1:i+T+1] for i in ix]).to(device)
    return x,y

m = GPTLanguageModel(vocab_size, n_embd, n_head, n_layer, block_size, dropout).to(device)
opt = torch.optim.AdamW(m.parameters(), lr=3e-4)


start_time = time.time()

# train loop (tiny)
for it in range(max_iters):
    xb,yb = get_batch("train")
    logits, loss = m(xb, yb)
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    if it % 500 == 0: 
        print(f"iter {it} loss {loss.item():.4f}. Running time: {time.time() - start_time:.2f} s")

# save
os.makedirs("ckpts", exist_ok=True)
torch.save({
    "model_state": m.state_dict(),
    "config": dict(n_embd=n_embd, n_head=n_head, n_layer=n_layer, block_size=block_size, dropout=dropout, vocab_size=vocab_size),
}, "ckpts/tinyLM.pt")

with open("ckpts/vocab.json","w",encoding="utf-8") as f:
    json.dump({"vocab": vocab, "token_pattern": TOKEN_RE.pattern}, f, ensure_ascii=False)

end_time = time.time()
total_time = end_time - start_time 

total_tokens = batch_size * block_size * max_iters

latency = total_time / max_iters   # sec per iteration (batch)
tokens_per_sec = total_tokens / total_time

print(f"Total training time: {total_time:.2f} s")
print(f"Average latency per iteration: {latency*1000:.2f} ms")
print(f"Total tokens: {total_tokens}")
print(f"Throughput: {tokens_per_sec:.2f} tokens/sec")