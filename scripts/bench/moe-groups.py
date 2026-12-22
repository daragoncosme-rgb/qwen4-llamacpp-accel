#!/usr/bin/env python3
"""Group the MoE layers of a GGUF by the quantization of their experts and check that the llama.cpp MoE cache can hold them.

llama.cpp (--moe-cache-mib) keeps one cache per *layout*: layers whose expert tensors have the same types and sizes share
one set of slots. A quant that mixes types per layer ("dynamic" or "RCO" quants) splits the cache in many small groups.
A group is only used when it has a slot for every expert that a batch can select:

    slots >= parallel requests * (1 + draft depth) * experts used per token

Otherwise the experts of its layers are computed on the CPU, which costs far more than a cache miss.

    python moe-groups.py model-00001-of-00002.gguf                       # list the groups
    python moe-groups.py model.gguf --parallel 4 --cache-mib 1400 --groups 5   # the 5 largest groups + the -ot argument
    python moe-groups.py model.gguf --parallel 4 --cache-mib 600 --layers 0-21 # check a given choice

Only needs the Python standard library. Reads the header of one file: give it the shard that holds the experts.
"""
import argparse, collections, struct

FIXED = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
TYPES = {0: 'f32', 1: 'f16', 2: 'q4_0', 3: 'q4_1', 6: 'q5_0', 7: 'q5_1', 8: 'q8_0', 10: 'q2_K', 11: 'q3_K', 12: 'q4_K', 13: 'q5_K',
         14: 'q6_K', 16: 'iq2_xxs', 17: 'iq2_xs', 18: 'iq3_xxs', 19: 'iq1_s', 20: 'iq4_nl', 21: 'iq3_s', 22: 'iq2_s', 23: 'iq4_xs',
         29: 'iq1_m', 30: 'bf16'}


def read_header(path):
    with open(path, 'rb') as f:
        if f.read(4) != b'GGUF':
            raise SystemExit('not a GGUF file: ' + path)
        _, n_tensors, n_kv = struct.unpack('<IQQ', f.read(20))

        def string():
            return f.read(struct.unpack('<Q', f.read(8))[0]).decode('utf-8', 'replace')

        def value(t):
            if t == 8:
                return string()
            if t == 9:
                et, n = struct.unpack('<IQ', f.read(12))
                if et in FIXED:
                    f.seek(struct.calcsize(FIXED[et]) * n, 1)
                    return None
                return [value(et) for _ in range(n)] and None
            return struct.unpack('<' + FIXED[t], f.read(struct.calcsize(FIXED[t])))[0]

        kv = {}
        for _ in range(n_kv):
            k = string()
            kv[k] = value(struct.unpack('<I', f.read(4))[0])
        tensors = []
        for _ in range(n_tensors):
            name = string()
            nd, = struct.unpack('<I', f.read(4))
            ne = struct.unpack('<%dQ' % nd, f.read(8 * nd))
            t, off = struct.unpack('<IQ', f.read(12))
            tensors.append((off, name, ne, t))
        align = kv.get('general.alignment') or 32
        data = (f.tell() + align - 1) // align * align
        f.seek(0, 2)
        end = f.tell() - data
    tensors.sort()
    return kv, tensors, end


def parse_layers(s):
    res = set()
    for part in s.replace('|', ',').split(','):
        a, _, b = part.partition('-')
        res.update(range(int(a), int(b or a) + 1))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('gguf')
    ap.add_argument('--parallel', type=int, default=1, help='parallel requests (-np)')
    ap.add_argument('--draft', type=int, default=0, help='draft depth (--spec-draft-n-max), 0 without speculative decoding')
    ap.add_argument('--cache-mib', type=float, help='--moe-cache-mib')
    ap.add_argument('--groups', type=int, help='take the N largest groups')
    ap.add_argument('--layers', help='check these layers instead, e.g. 0-21 or 3,7,8')
    a = ap.parse_args()

    kv, tensors, end = read_header(a.gguf)
    arch = kv['general.architecture']
    n_used = kv[arch + '.expert_used_count']
    n_main = kv[arch + '.block_count'] - (kv.get(arch + '.nextn_predict_layers') or 0)
    layers = collections.defaultdict(dict)
    n_expert = 0
    for i, (off, name, ne, t) in enumerate(tensors):
        if name.startswith('blk.') and '_exps.' in name and name.endswith('.weight'):
            size = (tensors[i + 1][0] if i + 1 < len(tensors) else end) - off
            _, il, part, _ = name.split('.')
            layers[int(il)][part] = (t, size)
            n_expert = ne[2]
    if not layers:
        raise SystemExit('no expert tensors in this file (is it the right shard?)')
    groups = collections.defaultdict(list)
    for il, parts in sorted(layers.items()):
        if il < n_main:   # the MTP block is not part of the main graph
            groups[tuple(sorted((p, t, s) for p, (t, s) in parts.items()))].append(il)
    order = sorted(groups.items(), key=lambda g: (-len(g[1]), g[1]))

    print('%s: %d MoE layers, %d experts, %d used per token, %d layouts\n' % (arch, sum(map(len, groups.values())), n_expert, n_used, len(groups)))
    if a.layers:
        want = parse_layers(a.layers)
        chosen = [(k, [i for i in v if i in want]) for k, v in order]
        chosen = [g for g in chosen if g[1]]
    else:
        chosen = order[:a.groups] if a.groups else order
    mib = lambda k: sum(s for _, _, s in k) / 2**20
    total = sum(mib(k) * len(v) for k, v in chosen)
    need = min(a.parallel * (1 + a.draft) * n_used, n_expert)
    bad = 0
    for k, v in chosen:
        line = '%2d layers x %4.0f MiB  %-34s %s' % (len(v), mib(k), ' '.join('%s=%s' % (p.replace('ffn_', '').replace('_exps', ''), TYPES.get(t, 'type%d' % t)) for p, t, _ in k), ','.join(map(str, v)))
        if a.cache_mib:
            # the budget is split by the size of the experts, one extra slot per group is reserved (approximate: ignores the alignment)
            slots = min(int(a.cache_mib * mib(k) * len(v) / total / (mib(k) / n_expert)) - 1, len(v) * n_expert)
            ok = slots >= need
            bad += 0 if ok else len(v)
            line = '%-6s %4d slots | ' % ('ok' if ok else 'TOO FEW', slots) + line
        print(line)
    print('\nexperts of these layers: %.0f MiB of host memory' % total)
    if a.cache_mib:
        print('slots needed per group: %d' % need)
        print('all the groups can use the cache' if not bad else '%d layers would be computed on the CPU: take fewer or larger groups, or a larger cache' % bad)
    if a.layers or a.groups:
        print('\n-ot "blk\\.(%s)\\.ffn_.*_exps\\.=CPU"' % '|'.join(map(str, sorted(i for _, v in chosen for i in v))))


if __name__ == '__main__':
    main()
