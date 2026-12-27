#!/usr/bin/env python3
"""m40forge long-context check: decode speed at several fill levels, and whether the model still reads all of the context.

    python3 -I forge/bench/longctx.py --url http://127.0.0.1:8080 --sizes 0,4000,16000,32000

The server must be a llama-server (it uses /completion and /tokenize) with one slot and a context larger than the biggest
size. The text is made of the licence texts of the system plus 30 made-up lines "The maintenance code of locker X is NNNN.",
spread evenly, and one marked paragraph in the middle. Per size:

    speed   two prompts after the text (German prose, Python code), 280 tokens, greedy
    facts   asks for all 30 codes, ten per request; counts exact matches
    copy    asks for the marked paragraph word for word; compares word by word

The texts depend only on the size and on the licence files, so two servers on one machine get the same requests. The prompts
use the ChatML template with thinking off. This is a small synthetic test, not a benchmark of the model. Stdlib only.
"""
import argparse
import difflib
import glob
import json
import os
import random
import re
import statistics
import sys
import urllib.error
import urllib.request

SPEED = {
    'prose_de': 'Erklaere in etwa 250 Woertern auf Deutsch, wie ein Kuehlschrank funktioniert.',
    'code': ('Write a Python function that parses a CSV file with a header row and returns a list of dicts, with type '
             'hints, a docstring and error handling for missing files. Then show a short usage example.'),
}
NAMES = ('Amber Basil Cedar Dahlia Ebony Fern Garnet Hazel Indigo Jasper Kelp Lotus Maple Nettle Olive Pearl Quartz Rowan '
         'Sage Thistle Umber Violet Willow Yarrow Zircon Birch Clover Daisy Elder Flint').split()


def post(url, path, body, timeout=1800):
    req = urllib.request.Request(url.rstrip('/') + path, data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        sys.exit(f'{path}: HTTP {e.code} {e.read(300).decode(errors="replace")}')
    except urllib.error.URLError as e:
        sys.exit(f'no answer from {url} ({e.reason})')


def ask(url, text, question, n):
    prompt = f'<|im_start|>user\n{text}{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    return post(url, '/completion', {'prompt': prompt, 'n_predict': n, 'temperature': 0, 'cache_prompt': True,
                                     'stop': ['<|im_end|>']})


def paragraphs(pattern):
    out = []
    for name in sorted(glob.glob(pattern)):
        if os.path.islink(name) or not os.path.isfile(name):
            continue
        with open(name, errors='replace') as f:
            out += [' '.join(p.split()) for p in re.split(r'\n\s*\n', f.read())]
    out = [p for p in out if len(p) > 200]
    if len(out) < 50:
        sys.exit(f'too little text in {pattern}, pass other files with --text')
    random.Random(7).shuffle(out)
    return out


def build(size, source, count):
    """Text of about `size` tokens, the codes in it, and the marked paragraph."""
    if not size:
        return '', {}, ''
    parts, n = [], 0
    while n < size - 900:
        p = source[len(parts) % len(source)]
        parts.append(p)
        n += count(p) + 2
    rnd = random.Random(size)
    names = NAMES[:]
    rnd.shuffle(names)
    codes = {k: str(rnd.randrange(1000, 9999)) for k in names}
    middle = len(parts) * 45 // 100
    while middle < len(parts) - 1 and len(parts[middle].split()) < 110:
        middle += 1
    passage = ' '.join(parts[middle].split()[:140])
    parts[middle] = f'[PASSAGE K7] {passage} [END OF K7]'
    step = len(parts) / len(names)
    for i, k in reversed(list(enumerate(names))):
        parts.insert(int(i * step + step / 2), f'The maintenance code of locker {k} is {codes[k]}.')
    return 'Here is a long document.\n\n' + '\n\n'.join(parts) + '\n\n---\n\n', codes, passage


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--url', default='http://127.0.0.1:8080')
    ap.add_argument('--sizes', default='0,4000,16000,32000', help='context sizes in tokens, comma separated')
    ap.add_argument('--runs', type=int, default=2)
    ap.add_argument('--text', default='/usr/share/common-licenses/*', help='files to build the text from (glob)')
    ap.add_argument('--json', help='write every single result here')
    a = ap.parse_args()
    source = paragraphs(a.text)
    rows = []
    print(f'{"context":>8} {"prose tok/s":>12} {"code tok/s":>11} {"facts":>7} {"copy":>6}')
    for size in [int(s) for s in a.sizes.split(',')]:
        text, codes, passage = build(size, source, lambda s: len(post(a.url, '/tokenize', {'content': s})['tokens']))
        speed = {k: [] for k in SPEED}
        for _ in range(a.runs):
            for k, q in SPEED.items():
                t = ask(a.url, text, q, 280)['timings']
                speed[k].append(t['predicted_per_second'])
                rows.append({'test': 'speed', 'size': size, 'prompt': k, 'timings': t})
        facts = copy = '-'
        if size:
            names, right = list(codes), 0
            random.Random(1).shuffle(names)
            for i in range(0, len(names), 10):
                part = names[i:i + 10]
                out = ask(a.url, text, 'What are the maintenance codes of these lockers: ' + ', '.join(part) + '? Answer with '
                          'one line per locker in the form "Name: code" and nothing else.', 160)['content']
                got = dict(re.findall(r'(\w+)\W+(\d{4})', out))
                right += sum(got.get(k) == codes[k] for k in part)
                rows.append({'test': 'facts', 'size': size, 'wrong': {k: got.get(k) for k in part if got.get(k) != codes[k]}})
            facts = f'{right}/{len(names)}'
            out = ask(a.url, text, 'Repeat the text between [PASSAGE K7] and [END OF K7] word for word. Output only that '
                      'text.', 420)['content']
            words = out.replace('[PASSAGE K7]', '').replace('[END OF K7]', '').split()
            ratio = difflib.SequenceMatcher(None, passage.split(), words, autojunk=False).ratio()
            copy = f'{100 * ratio:.0f} %'
            rows.append({'test': 'copy', 'size': size, 'ratio': ratio, 'text': out})
        print(f'{size:>8} {statistics.median(speed["prose_de"]):>12.1f} {statistics.median(speed["code"]):>11.1f} '
              f'{facts:>7} {copy:>6}', flush=True)
    if a.json:
        with open(a.json, 'w') as f:
            json.dump(rows, f, indent=1)


if __name__ == '__main__':
    main()
