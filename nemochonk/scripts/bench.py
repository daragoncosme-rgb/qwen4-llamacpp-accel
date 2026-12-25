"""Alternating A/B runs of the NemoChonk engine. Python 3, no packages.

  python bench.py --model M.gguf --passes 5 --variant "before=old.exe" --variant "after=new.exe;NCX_CPU_SPIN_US=0;--kv=q8_0"

A variant is NAME=EXE[;VAR=value][;--option=value]... Variants take turns in every pass, so a slow drift of the PC hits all of them.
Add --mtp HEAD.gguf --mtp-device 1 to measure MTP with the "spec" command (it prints a plain GEN line and an MTP line per prompt).
"""
import argparse, os, re, statistics as st, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
LINE = re.compile(r'^(GEN|MTP) (\S+) prefill (\d+) tok ([\d.]+)s \| decode (\d+) tok ([\d.]+)s \(([\d.]+) tok/s\)', re.M)
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('--model', required=True); p.add_argument('--variant', action='append', required=True)
p.add_argument('--passes', type=int, default=5); p.add_argument('--prompts', default=os.path.join(HERE, 'prompts.json'))
p.add_argument('--gen', type=int, default=128); p.add_argument('--ctx', type=int, default=245760)
p.add_argument('--kv', default='q8_0'); p.add_argument('--cpu-experts', type=int, default=6)
p.add_argument('--mtp'); p.add_argument('--mtp-device', type=int); p.add_argument('--logs', default='bench-logs')
a = p.parse_args(); os.makedirs(a.logs, exist_ok=True)
T = {}
for n in range(1, a.passes + 1):
    for v in a.variant:
        name, rest = v.split('=', 1); exe, *extra = rest.split(';'); env = dict(os.environ); opts = []
        for e in extra:
            k, _, x = e.partition('=')
            if k.startswith('--'): opts += [k] + ([x] if x else [])
            else: env[k] = x
        cmd = [exe, 'spec' if a.mtp else 'gen', '--model', a.model, '--prompts', a.prompts, '--max-prompts', '4', '--gen', str(a.gen),
               '--ctx', str(a.ctx), '--kv', a.kv, '--cpu-experts', str(a.cpu_experts)]
        if a.mtp:
            cmd += ['--dmtp5', a.mtp]
            if a.mtp_device is not None: cmd += ['--dmtp5-device', str(a.mtp_device)]
            env.setdefault('NCX_MTP_DEPTH', '1'); env.setdefault('NCX_DCUT', '0')
        r = subprocess.run(cmd + opts, env=env, capture_output=True, text=True, encoding='utf-8', errors='replace')
        with open(os.path.join(a.logs, f'{name}_{n}.log'), 'w', encoding='utf-8') as f: f.write(' '.join(cmd + opts) + '\n' + r.stderr + '\n' + r.stdout)
        got = LINE.findall(r.stdout)
        for mode, q, pn, ps, _, _, t in got: T.setdefault((name, mode), {}).setdefault(q, []).append((float(t), int(pn) / float(ps)))
        print(f'pass {n} {name}: ' + (', '.join(f'{m} {q} {t}' for m, q, *_, t in got) or f'exit code {r.returncode}: {r.stderr[-300:]}'), flush=True)
if not T: sys.exit('no measurements')
print()
for (name, mode), d in T.items():
    for q, x in d.items():
        g = [t for t, _ in x]
        print(f'{name:12} {mode} {q:10} {st.median(g):6.2f} tok/s [{min(g):.2f}-{max(g):.2f}]  prefill {st.median(y for _, y in x):7.1f} tok/s')
    print(f'{name:12} {mode} mean of the medians: {st.mean(st.median(t for t, _ in x) for x in d.values()):.1f} tok/s')
