#!/usr/bin/env python3
"""m40forge benchmark client: decode speed (greedy and with chat sampling) and prefill speed of a running server.

    python3 -I forge/bench/bench.py --url http://127.0.0.1:8080                      # llama-server (OpenAI API)
    python3 -I forge/bench/bench.py --api ollama --url http://127.0.0.1:11434 --model NAME

Tests (default: all): greedy (temperature 0; prompts prose_de, code, json), sampling (prose_de with temperature 0.6,
top_k 20, top_p 0.95, min_p 0, presence_penalty 1.0, the settings chat front ends typically send) and prefill (a fresh
~7.6k-token prompt: the words of a long text in a new random order every run, so no prompt cache can help).

Speeds come from the server's own timings: llama-server `timings` (predicted_per_second, prompt_per_second, draft
acceptance) or Ollama's eval_count/eval_duration and prompt_eval_count/prompt_eval_duration. Single request, no
concurrency. Every test runs --runs times after one warm-up request; the summary is the median. Stdlib only.
"""
import argparse
import json
import os
import random
import statistics
import sys
import time
import urllib.error
import urllib.request

PROMPTS = {
    # the prompts behind docs/m40forge/RESULTS.md
    'prose_de': 'Erklaere in etwa 250 Woertern auf Deutsch, wie ein Kuehlschrank funktioniert.',
    'code': ('Write a Python function that parses a CSV file with a header row and returns a list of dicts, with type '
             'hints, a docstring and error handling for missing files. Then show a short usage example.'),
    'json': ('Gib eine JSON-Liste mit 8 Objekten zurueck, jedes mit den Feldern name, stadt, plz und telefon '
             '(erfundene Werte). Nur das JSON.'),
    # extra, not part of the published table
    'prose_en': 'Explain in about 250 words how a refrigerator works.',
}
SAMPLING = {'temperature': 0.6, 'top_k': 20, 'top_p': 0.95, 'min_p': 0.0, 'presence_penalty': 1.0}
PREFILL_FILES = ['/usr/share/common-licenses/GPL-3', '/usr/share/licenses/common/GPL3/license.txt',
                 '/usr/share/licenses/spdx/GPL-3.0-only.txt']


def post(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r), time.time() - t0
    except urllib.error.HTTPError as e:
        sys.exit(f'{url}: HTTP {e.code} {e.read(300).decode(errors="replace")}')
    except urllib.error.URLError as e:
        sys.exit(f'no answer from {url} ({e.reason}): start the server first (forge/scripts/serve.sh) and wait until it has loaded')


class OpenAI:
    """llama-server /v1/chat/completions with its `timings` extension."""

    def __init__(self, a):
        self.url, self.model, self.timeout = a.url.rstrip('/') + '/v1/chat/completions', a.model or 'm40forge', a.timeout

    def chat(self, text, n, sampling, fresh):
        body = {'model': self.model, 'max_tokens': n, 'messages': [{'role': 'user', 'content': text}],
                'chat_template_kwargs': {'enable_thinking': False}, 'stream': False}
        body.update(sampling or {'temperature': 0.0})
        if fresh:
            body['cache_prompt'] = False
        res, wall = post(self.url, body, self.timeout)
        t = res.get('timings', {})
        return {'gen_tps': t.get('predicted_per_second'), 'gen_n': t.get('predicted_n'),
                'prompt_tps': t.get('prompt_per_second'), 'prompt_n': t.get('prompt_n'),
                'draft_n': t.get('draft_n'), 'draft_acc': t.get('draft_n_accepted'), 'wall_s': round(wall, 2),
                'text': (res['choices'][0]['message'].get('content') or '')}


class Ollama:
    """Ollama /api/chat (native API: it reports eval and prompt-eval durations)."""

    def __init__(self, a):
        if not a.model:
            sys.exit('--api ollama needs --model NAME')
        self.url, self.model, self.timeout = a.url.rstrip('/') + '/api/chat', a.model, a.timeout

    def chat(self, text, n, sampling, fresh):
        opts = {'num_predict': n}
        opts.update(sampling or {'temperature': 0.0})
        body = {'model': self.model, 'stream': False, 'think': False, 'options': opts,
                'messages': [{'role': 'user', 'content': text}]}
        res, wall = post(self.url, body, self.timeout)

        def rate(cnt, dur):
            return cnt / (dur / 1e9) if cnt and dur else None
        return {'gen_tps': rate(res.get('eval_count'), res.get('eval_duration')), 'gen_n': res.get('eval_count'),
                'prompt_tps': rate(res.get('prompt_eval_count'), res.get('prompt_eval_duration')),
                'prompt_n': res.get('prompt_eval_count'), 'draft_n': None, 'draft_acc': None, 'wall_s': round(wall, 2),
                'text': (res.get('message') or {}).get('content') or ''}


def prefill_prompt(words, n_words, rng):
    w = words[:]
    rng.shuffle(w)
    return ' '.join(w[:n_words]) + '\n\nHow many words does this text have, roughly? Answer with one number.'


def fmt(x, nd=1):
    return '-' if x is None else f'{x:.{nd}f}'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--url', default='http://127.0.0.1:8080')
    ap.add_argument('--api', choices=['openai', 'ollama'], default='openai')
    ap.add_argument('--model', default='', help='model name (required for Ollama)')
    ap.add_argument('--tests', default='greedy,sampling,prefill', help='comma list of greedy, sampling, prefill')
    ap.add_argument('--prompts', default='prose_de,code,json', help=f'greedy prompts, from {",".join(PROMPTS)}')
    ap.add_argument('--runs', type=int, default=3)
    ap.add_argument('--max-tokens', type=int, default=400)
    ap.add_argument('--prefill-file', default=None, help='text for the prefill test (default: GPL-3 license text)')
    ap.add_argument('--prefill-words', type=int, default=5500, help='words of that text per prompt (~7.6k tokens)')
    ap.add_argument('--no-warmup', action='store_true')
    ap.add_argument('--timeout', type=int, default=1800)
    ap.add_argument('--json', default=None, help='write all runs and the summary to this file')
    a = ap.parse_args()

    api = Ollama(a) if a.api == 'ollama' else OpenAI(a)
    tests = [t.strip() for t in a.tests.split(',') if t.strip()]
    rng = random.Random()
    runs, summary = [], {}
    prefill_file = a.prefill_file or next((p for p in PREFILL_FILES if os.path.isfile(p)), None)
    if 'prefill' in tests and not (prefill_file and os.path.isfile(prefill_file)):
        sys.exit('no text for the prefill test: pass --prefill-file FILE (any long plain text) or --tests greedy,sampling')

    if not a.no_warmup:
        api.chat('Say hello.', 16, None, False)

    def record(test, prompt, i, r):
        r = dict(r, test=test, prompt=prompt, run=i)
        acc = f", MTP {r['draft_acc']}/{r['draft_n']}" if r.get('draft_n') else ''
        if test == 'prefill':
            print(f'  {test:8} run {i}: {fmt(r["prompt_tps"], 0)} tok/s prefill ({r["prompt_n"]} prompt tokens)')
        else:
            print(f'  {test:8} {prompt:9} run {i}: {fmt(r["gen_tps"])} tok/s ({r["gen_n"]} tokens{acc})')
        r.pop('text', None)
        runs.append(r)
        return r

    for test in tests:
        if test == 'greedy':
            for p in [p.strip() for p in a.prompts.split(',') if p.strip()]:
                if p not in PROMPTS:
                    sys.exit(f'unknown prompt {p}')
                v = [record(test, p, i, api.chat(PROMPTS[p], a.max_tokens, None, False))['gen_tps'] for i in range(1, a.runs + 1)]
                summary[f'greedy/{p}'] = statistics.median([x for x in v if x is not None] or [0])
        elif test == 'sampling':
            v = [record(test, 'prose_de', i, api.chat(PROMPTS['prose_de'], a.max_tokens, SAMPLING, False))['gen_tps']
                 for i in range(1, a.runs + 1)]
            summary['sampling/prose_de'] = statistics.median([x for x in v if x is not None] or [0])
        elif test == 'prefill':
            words = open(prefill_file, encoding='utf-8', errors='replace').read().split()
            if len(words) < a.prefill_words:
                words = (words * (a.prefill_words // max(len(words), 1) + 1))
            v = [record(test, 'text', i, api.chat(prefill_prompt(words, a.prefill_words, rng), 16, None, True))['prompt_tps']
                 for i in range(1, a.runs + 1)]
            summary['prefill'] = statistics.median([x for x in v if x is not None] or [0])
        else:
            sys.exit(f'unknown test {test}')

    print('median tok/s: ' + ', '.join(f'{k} {fmt(v, 0 if k == "prefill" else 1)}' for k, v in summary.items()))
    if a.json:
        with open(a.json, 'w') as f:
            json.dump({'url': a.url, 'api': a.api, 'model': a.model, 'runs': runs, 'median': summary}, f, indent=1)


if __name__ == '__main__':
    main()
