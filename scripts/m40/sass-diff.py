#!/usr/bin/env python3
# Compare the SASS of two builds per kernel (text from `cuobjdump -sass -arch sm_52 libggml-cuda.so`,
# build-fat.sh writes it to <build>/m40-check/sass-sm_52.txt). Kernels are matched by mangled name; a name that
# occurs in several ELF images is compared as a sorted list of body hashes.
# Usage: python3 -I sass-diff.py OLD.txt NEW.txt [--filter REGEX] [--show N]
import argparse
import hashlib
import re
import sys
from collections import defaultdict


def kernels(path):
    out = defaultdict(list)
    name, body = None, []

    def flush():
        if name is not None:
            out[name].append(hashlib.sha256('\n'.join(body).encode()).hexdigest())

    for line in open(path, errors='replace'):
        s = line.strip()
        m = re.match(r'Function : (\S+)', s)
        if m:
            flush()
            name, body = m.group(1), []
            continue
        if s.startswith('Fatbin ') or s.startswith('code for ') or s.startswith('arch = '):
            flush()
            name, body = None, []
            continue
        if name is not None and s:
            body.append(re.sub(r'\s+', ' ', s))
    flush()
    return {k: sorted(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('old')
    ap.add_argument('new')
    ap.add_argument('--filter', default=None, help='only kernels whose mangled name matches this regex')
    ap.add_argument('--show', type=int, default=20)
    a = ap.parse_args()
    ka, kb = kernels(a.old), kernels(a.new)
    if a.filter:
        r = re.compile(a.filter)
        ka = {k: v for k, v in ka.items() if r.search(k)}
        kb = {k: v for k, v in kb.items() if r.search(k)}
    common = sorted(set(ka) & set(kb))
    same = [k for k in common if ka[k] == kb[k]]
    diff = [k for k in common if ka[k] != kb[k]]
    only_a = sorted(set(ka) - set(kb))
    only_b = sorted(set(kb) - set(ka))
    print(f'kernels old {len(ka)} new {len(kb)} common {len(common)} identical {len(same)} different {len(diff)} '
          f'only-old {len(only_a)} only-new {len(only_b)}')
    for title, names in (('different', diff), ('only in old', only_a), ('only in new', only_b)):
        if names:
            print(f'--- {title} ({len(names)}):')
            for k in names[:a.show]:
                print('  ' + k)
            if len(names) > a.show:
                print(f'  ... {len(names) - a.show} more')
    sys.exit(0 if not diff and not only_a and not only_b else 1)


if __name__ == '__main__':
    main()
