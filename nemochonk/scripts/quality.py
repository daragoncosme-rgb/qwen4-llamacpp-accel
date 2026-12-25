"""Compares the outputs of two builds on the same forced tokens: KL over the reference's top 64, top-1 agreement and NLL.

First, once per build:   ncx golden --model M.gguf --prompts quality-prompts.json --out DIR
Then:                    python quality.py quality-prompts.json REFERENCE_DIR OTHER_DIR [OTHER_DIR ...]
"""
import json, math, os, struct, sys

def read(path):
    """count, then per position: float32 log-sum-exp, int32[64] token ids, float32[64] logits -> list of {token: log-probability}"""
    b = open(path, 'rb').read(); n, = struct.unpack_from('<i', b); o = 4; out = []
    for _ in range(n):
        lse, = struct.unpack_from('<f', b, o); ids = struct.unpack_from('<64i', b, o + 4); v = struct.unpack_from('<64f', b, o + 260); o += 772
        out.append({i: x - lse for i, x in zip(ids, v)})
    return out

if len(sys.argv) < 4: sys.exit(__doc__)
prompts = {o['id']: o['ids'] for o in json.load(open(sys.argv[1]))}; ref = sys.argv[2]
for other in sys.argv[3:]:
    kl = []; same = n = m = 0; na = nb = 0.0
    for name, ids in prompts.items():
        A = read(os.path.join(ref, name + '.bin')); B = read(os.path.join(other, name + '.bin'))
        for p, (a, b) in enumerate(zip(A, B)):
            low = min(b.values()); kl.append(sum(math.exp(x) * (x - b.get(i, low)) for i, x in a.items()))
            same += max(a, key=a.get) == max(b, key=b.get); n += 1
            if p + 1 < len(ids) and ids[p + 1] in a and ids[p + 1] in b: na -= a[ids[p + 1]]; nb -= b[ids[p + 1]]; m += 1
    print(f'{other} vs {ref}: {n} positions, mean KL {sum(kl) / n:.5f}, same top-1 {100 * same / n:.2f}%, NLL {na / m:.4f} -> {nb / m:.4f} ({m} comparable)')
