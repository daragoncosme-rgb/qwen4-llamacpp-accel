#!/usr/bin/env python3
"""Benchmark llama-server as several coding agents use it: N clients at once, several turns each, a growing context.

Every agent sends a piece of source code with a task, then two more turns that append a "tool result" with more code.
The prompt of one agent therefore slows down the generation of the others, as in real use. Greedy sampling.

    python run-agents.py --exe bin-cuda/llama-server.exe --source big_file.cs --variants agents-example.txt \\
        --base "-m model.gguf -ngl 99 -c 230000 -fa on -ctk q8_0 -ctv q8_0" --agents 4

--variants: lines "name | arguments | ENV=value ENV2=value" (the environment is optional, '#' = comment).
--edit:     one turn per agent: a large file (28,000 characters unless --chars says otherwise) that must be returned whole with one small
            change, as when an agent edits a big project. Most of the answer is already in the context.
--images:   instead of the turns, sends images (generated, no files needed) while two agents generate text and reports how
            much text they produced meanwhile. Needs --mmproj in the arguments.

Reported: wall time, tokens/s per agent (median, min, max over all the answers) and the total (generated tokens / wall
time, prompts included). One JSON line per variant is appended to --out. Only needs the Python standard library.
"""
import argparse, base64, json, os, shlex, statistics, struct, subprocess, sys, threading, time, urllib.request, zlib

TASKS = ['Rewrite this file with async/await where it makes sense. Return only the code.',
         'Return the full code with documentation comments on every method. Only code.',
         'Write complete unit tests for this code. Only code.',
         'Split this code into smaller classes. Return only the code.']

EDITS = ['Return this whole file again, unchanged except for one thing: add a null check to the first public method. Only the code.',
         'Return this whole file again, unchanged except for one thing: rename the first private field. Only the code.',
         'Return this whole file again, unchanged except for one thing: add a one-line comment above the first class. Only the code.',
         'Return this whole file again, unchanged except for one thing: make the first class sealed. Only the code.']


def call(port, path, body, timeout=900):
    rq = urllib.request.Request('http://127.0.0.1:%d%s' % (port, path), json.dumps(body).encode(), {'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(rq, timeout=timeout))


def complete(port, prompt, n, slot):
    return call(port, '/completion', {'prompt': prompt, 'n_predict': n, 'temperature': 0, 'seed': 42, 'cache_prompt': True,
                                      'id_slot': slot, 'ignore_eos': True})


def png(w, h, seed):
    rows = bytearray()
    for y in range(h):
        rows.append(0)
        for bx in range(0, w, 32):
            c = ((bx // 32 * 37 + y // 32 * 91 + seed * 53) & 255, (bx // 32 * 11 + seed * 7) & 255, (y // 32 * 23) & 255)
            rows += bytes(c) * min(32, w - bx)
    chunk = lambda t, d: struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d))
    return b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(bytes(rows), 1)) + chunk(b'IEND', b'')


def bench_agents(a, port, source):
    out, errors = [], []

    def agent(i):
        piece = lambda k: source[(i * a.turns + k) * a.chars:(i * a.turns + k + 1) * a.chars]
        p = '<|im_start|>user\n%s\n```\n%s\n```<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n```\n' % ((EDITS if a.edit else TASKS)[i % len(TASKS)], piece(0))
        try:
            for t in range(a.turns):
                r = complete(port, p, a.tokens, i)
                out.append(r['timings'])
                p += r['content'] + '<|im_end|>\n<|im_start|>user\nTool result:\n```\n%s\n```\nContinue.<|im_end|>\n<|im_start|>assistant\n' % piece(t + 1)[:a.chars // 2]
        except Exception as e:
            errors.append(str(e))

    complete(port, 'Hello', 16, 0)
    t0 = time.time()
    th = [threading.Thread(target=agent, args=(i,)) for i in range(a.agents)]
    [t.start() for t in th]
    [t.join() for t in th]
    wall = time.time() - t0
    if not out:
        return {'error': errors[:1] or ['no answers']}
    tg = [x['predicted_per_second'] for x in out]
    gen = sum(x['predicted_n'] for x in out)
    return {'answers': len(out), 'expected': a.agents * a.turns, 'wall_s': round(wall, 1), 'agent_median': round(statistics.median(tg), 1),
            'agent_min': round(min(tg), 1), 'agent_max': round(max(tg), 1), 'total': round(gen / wall, 1), 'prompt_n': sum(x['prompt_n'] for x in out),
            'generated_n': gen, 'draft_n': sum(x.get('draft_n') or 0 for x in out), 'draft_accepted': sum(x.get('draft_n_accepted') or 0 for x in out)}


def bench_images(a, port):
    stop, done, res = [False], [], []

    def writer(i):
        while not stop[0]:
            try:
                complete(port, 'Write a long story about agent number %d and a dog.' % i, 25, i)
                done.append(time.time())
            except Exception:
                return

    th = [threading.Thread(target=writer, args=(i,), daemon=True) for i in (0, 1)]
    [t.start() for t in th]
    time.sleep(2)
    for w, h in ((1024, 768), (1920, 1080), (3840, 2160)):
        img = {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(png(w, h, w)).decode()}}
        t0 = time.time()
        try:
            r = call(port, '/v1/chat/completions', {'messages': [{'role': 'user', 'content': [img, {'type': 'text', 'text': 'Describe the image in one sentence.'}]}],
                                                    'max_tokens': 40, 'temperature': 0})
            dt = time.time() - t0
            res.append({'image': '%dx%d' % (w, h), 'seconds': round(dt, 1), 'prompt_n': r['usage']['prompt_tokens'],
                        'others_tok_s': round(25 * sum(t >= t0 for t in done) / dt, 1)})
        except Exception as e:
            res.append({'image': '%dx%d' % (w, h), 'error': str(e)})
            break
    stop[0] = True
    return {'images': res}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--exe', required=True)
    ap.add_argument('--base', required=True, help='arguments common to all the variants')
    ap.add_argument('--variants', required=True)
    ap.add_argument('--source', help='a large text file with source code (at least agents*turns*chars characters)')
    ap.add_argument('--agents', type=int, default=4)
    ap.add_argument('--turns', type=int, help='default: 3, or 1 with --edit')
    ap.add_argument('--tokens', type=int, help='generated tokens per turn (default: 500, or 2500 with --edit)')
    ap.add_argument('--chars', type=int, help='characters of code in the first prompt of each agent (default: 9000, or 28000 with --edit)')
    ap.add_argument('--only', help='comma separated names of the variants to run')
    ap.add_argument('--edit', action='store_true')
    ap.add_argument('--images', action='store_true')
    ap.add_argument('--port', type=int, default=8297)
    ap.add_argument('--out', default='results-agents.jsonl')
    a = ap.parse_args()
    a.turns, a.tokens, a.chars = a.turns or (1 if a.edit else 3), a.tokens or (2500 if a.edit else 500), a.chars or (28000 if a.edit else 9000)
    if not a.images:
        if not a.source:
            ap.error('--source is required')
        source = open(a.source, encoding='utf-8', errors='replace').read()
        if len(source) < a.agents * a.turns * a.chars:
            print('warning: --source is short, some prompts will be smaller', file=sys.stderr)
    split = lambda s: [x.strip('"') for x in shlex.split(s, posix=False)]   # keeps the backslashes of Windows paths and -ot patterns
    for line in open(a.variants, encoding='utf-8'):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        # '|' also separates layers in -ot patterns: only ' | ' with spaces is a field separator
        name, args, *env = [x.strip() for x in line.split(' | ')]
        if a.only and name not in a.only.split(','):
            continue
        environ = dict(os.environ, **dict(e.split('=', 1) for e in (env[0].split() if env else [])))
        log = open('agents-%s.log' % name, 'wb')
        p = subprocess.Popen([a.exe] + split(a.base) + split(args) + ['-np', str(max(a.agents, 3) if a.images else a.agents), '--host', '127.0.0.1', '--port', str(a.port)],
                             stdout=log, stderr=log, env=environ)
        try:
            ready = False
            for _ in range(600):
                time.sleep(0.5)
                if p.poll() is not None:
                    break
                try:
                    if json.load(urllib.request.urlopen('http://127.0.0.1:%d/health' % a.port, timeout=2))['status'] == 'ok':
                        ready = True
                        break
                except Exception:
                    pass
            r = {'error': 'the server did not start, see agents-%s.log' % name} if not ready else bench_images(a, a.port) if a.images else bench_agents(a, a.port, source)
        finally:
            if p.poll() is None:
                p.kill()
            p.wait()
            log.close()
            time.sleep(2)
        r = {'name': name, 'agents': a.agents, **({'edit': True} if a.edit else {}), **r}
        print(json.dumps(r), flush=True)
        with open(a.out, 'a', encoding='utf-8') as f:
            f.write(json.dumps(r) + '\n')


if __name__ == '__main__':
    main()
