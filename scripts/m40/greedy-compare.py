#!/usr/bin/env python3
# Greedy A/B check against a running llama-server (stdlib only).
#   run:     python3 -I greedy-compare.py run --url http://127.0.0.1:8099 --prompt-file p.txt --n 2000 --out a.json [--n-probs 5]
#   compare: python3 -I greedy-compare.py compare a.json b.json
# "run" stores token ids, text, timings and (with --n-probs) the top-k log-probs of every position. "compare" prints
# the first differing token, the share of identical tokens up to there and, with probs, the largest log-prob difference
# on the common prefix (0 means the logits were bit-identical as far as the JSON floats show).
import argparse
import json
import sys
import urllib.request


def run(a):
    prompt = open(a.prompt_file, encoding='utf-8').read()
    body = {
        'prompt': prompt, 'n_predict': a.n, 'temperature': 0.0, 'top_k': 1, 'seed': 1, 'ignore_eos': True,
        'cache_prompt': False, 'return_tokens': True, 'stream': False,
    }
    if a.n_probs > 0:
        body['n_probs'] = a.n_probs
    req = urllib.request.Request(a.url.rstrip('/') + '/completion', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=a.timeout) as r:
        res = json.load(r)
    probs = []
    for p in res.get('completion_probabilities', []) or []:
        top = p.get('top_logprobs') or p.get('probs') or []
        probs.append([[t.get('id'), t.get('logprob', t.get('prob'))] for t in top])
    out = {'tokens': res.get('tokens', []), 'content': res.get('content', ''), 'timings': res.get('timings', {}), 'probs': probs}
    json.dump(out, open(a.out, 'w'), indent=0)
    t = out['timings']
    print(f"{len(out['tokens'])} tokens, {t.get('predicted_per_second', 0):.2f} tok/s, "
          f"draft {t.get('draft_n_accepted', '?')}/{t.get('draft_n', '?')} -> {a.out}")


def compare(a):
    x, y = json.load(open(a.a)), json.load(open(a.b))
    ta, tb = x['tokens'], y['tokens']
    n = min(len(ta), len(tb))
    first = next((i for i in range(n) if ta[i] != tb[i]), None)
    upto = n if first is None else first
    print(f'tokens a {len(ta)} b {len(tb)}; identical prefix {upto}/{n}' + ('' if first is None else f' (first difference at {first}: {ta[first]} vs {tb[first]})'))
    same = sum(1 for i in range(n) if ta[i] == tb[i])
    print(f'same token at same position: {same}/{n} = {100.0 * same / max(n, 1):.2f} %')
    pa, pb = x.get('probs') or [], y.get('probs') or []
    if pa and pb:
        m = min(len(pa), len(pb), upto)
        worst, at, exact = 0.0, -1, 0
        for i in range(m):
            da = {t[0]: t[1] for t in pa[i]}
            db = {t[0]: t[1] for t in pb[i]}
            d = max((abs(da[k] - db[k]) for k in da.keys() & db.keys()), default=0.0)
            exact += d == 0.0 and pa[i] == pb[i]
            if d > worst:
                worst, at = d, i
        print(f'log-probs on the common prefix: {exact}/{m} positions bit-identical, max |diff| {worst:.3e}' + (f' at {at}' if at >= 0 else ''))
    sys.exit(0 if first is None and len(ta) == len(tb) else 1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--url', default='http://127.0.0.1:8099')
    r.add_argument('--prompt-file', required=True)
    r.add_argument('--n', type=int, default=2000)
    r.add_argument('--n-probs', type=int, default=0)
    r.add_argument('--timeout', type=int, default=1800)
    r.add_argument('--out', required=True)
    c = sub.add_parser('compare')
    c.add_argument('a')
    c.add_argument('b')
    a = ap.parse_args()
    run(a) if a.cmd == 'run' else compare(a)


if __name__ == '__main__':
    main()
