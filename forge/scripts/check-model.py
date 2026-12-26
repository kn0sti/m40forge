#!/usr/bin/env python3
"""Check a GGUF against an m40forge model profile (stdlib only, reads headers only).

    python3 -I forge/scripts/check-model.py [--source] MODEL|auto PATH.gguf

MODEL is a profile from forge/models (or `auto`: pick the profile whose FORGE_ARCH equals general.architecture).
For split models pass the first shard; the other shards are read from the same directory.
--source: PATH is a file you want to quantize. Checks the shapes and the MTP layer, not the tensor types.

The profile lists the hyperparameters (FORGE_CHECK_KV), the vocabulary size (FORGE_CHECK_VOCAB) and the tensor types
(FORGE_CHECK_TYPES) the fused kernels are written for. Other shapes or types do not stop llama-server: the kernel
matchers reject those windows and the stock llama.cpp kernels run instead, so the model works but slower. A missing MTP
layer does stop it, because the profiles start with MTP on (serve.sh --mtp 0 turns it off).
Exit code 0 = all checks pass.
"""
import os
import re
import struct
import sys

T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR, T_U64, T_I64, T_F64 = range(13)
SCALAR = {T_U8: 'B', T_I8: 'b', T_U16: 'H', T_I16: 'h', T_U32: 'I', T_I32: 'i', T_F32: 'f', T_BOOL: '?',
          T_U64: 'Q', T_I64: 'q', T_F64: 'd'}
GGML_TYPES = {0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 6: 'Q5_0', 7: 'Q5_1', 8: 'Q8_0', 9: 'Q8_1', 10: 'Q2_K',
              11: 'Q3_K', 12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 15: 'Q8_K', 16: 'IQ2_XXS', 17: 'IQ2_XS', 18: 'IQ3_XXS',
              19: 'IQ1_S', 20: 'IQ4_NL', 21: 'IQ3_S', 22: 'IQ2_S', 23: 'IQ4_XS', 24: 'I8', 25: 'I16', 26: 'I32',
              27: 'I64', 28: 'F64', 29: 'IQ1_M', 30: 'BF16', 34: 'TQ1_0', 35: 'TQ2_0', 39: 'MXFP4', 40: 'NVFP4',
              41: 'Q1_0', 42: 'Q2_0'}
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def read_header(path, keep_arrays=('tokenizer.ggml.tokens',)):
    """-> (kv dict, [(name, dims, type name)]); arrays other than keep_arrays are stored as their length only."""
    kv, tensors = {}, []
    with open(path, 'rb') as f:
        def raw(n):
            b = f.read(n)
            if len(b) != n:
                raise EOFError(f'{path}: truncated gguf header')
            return b

        def u32():
            return struct.unpack('<I', raw(4))[0]

        def u64():
            return struct.unpack('<Q', raw(8))[0]

        def string():
            return raw(u64()).decode('utf-8', errors='replace')

        def value(t, keep):
            if t in SCALAR:
                fmt = '<' + SCALAR[t]
                return struct.unpack(fmt, raw(struct.calcsize(fmt)))[0]
            if t == T_STR:
                return string()
            if t == T_ARR:
                et, n = u32(), u64()
                if keep:
                    return [value(et, True) for _ in range(n)]
                if et in SCALAR:
                    f.seek(n * struct.calcsize('<' + SCALAR[et]), 1)
                else:
                    for _ in range(n):
                        value(et, False)
                return ('array', n)
            raise ValueError(f'{path}: unknown gguf value type {t}')

        if raw(4) != b'GGUF':
            raise ValueError(f'{path}: not a GGUF file')
        u32()
        n_tensors, n_kv = u64(), u64()
        for _ in range(n_kv):
            key = string()
            kv[key] = value(u32(), key in keep_arrays)
        for _ in range(n_tensors):
            name = string()
            dims = [u64() for _ in range(u32())]
            ttype = u32()
            u64()
            tensors.append((name, dims, GGML_TYPES.get(ttype, f'type{ttype}')))
    return kv, tensors


def shards(path):
    m = re.match(r'^(.*-)(\d{5})-of-(\d{5})\.gguf$', path)
    if not m:
        return [path]
    n = int(m.group(3))
    return [f'{m.group(1)}{i:05d}-of-{n:05d}.gguf' for i in range(1, n + 1)]


def load_profile(name):
    path = name if os.path.isfile(name) else os.path.join(ROOT, 'forge', 'models', name + '.env')
    prof = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            k, v = line.split('=', 1)
            if len(v) >= 2 and v[0] == v[-1] and v[0] in '"\'':
                v = v[1:-1]
            prof[k] = v
    return prof


def main():
    args = [a for a in sys.argv[1:] if a != '--source']
    source = len(args) < len(sys.argv) - 1
    if len(args) != 2 or args[0] in ('-h', '--help'):
        print(__doc__.strip())
        return 2
    want, path = args
    kv, tensors = {}, []
    files = shards(path)
    for p in files:
        if not os.path.isfile(p):
            print(f'missing shard: {p}')
            return 2
        k, t = read_header(p)
        for key, val in k.items():
            kv.setdefault(key, val)
        tensors += t
    arch = kv.get('general.architecture', '?')
    if want == 'auto':
        cands = [f[:-4] for f in sorted(os.listdir(os.path.join(ROOT, 'forge', 'models'))) if f.endswith('.env')]
        want = next((c for c in cands if load_profile(c).get('FORGE_ARCH') == arch), None)
        if want is None:
            print(f'architecture {arch}: no m40forge profile (have: {", ".join(cands)}); see docs/m40forge/ADDING-A-MODEL.md')
            return 1
    prof = load_profile(want)
    print(f'{path}: arch {arch}, {len(files)} file(s), {len(tensors)} tensors -> profile {want} ({prof.get("FORGE_TITLE", "")})')

    bad, bad_types, no_mtp = 0, 0, False

    def report(ok, text):
        nonlocal bad
        bad += 0 if ok else 1
        print(f'  [{"ok" if ok else "!!"}] {text}')

    if prof.get('FORGE_ARCH') and prof['FORGE_ARCH'] != arch:
        report(False, f'general.architecture is {arch}, the profile is for {prof["FORGE_ARCH"]}')
    for item in prof.get('FORGE_CHECK_KV', '').split():
        key, exp = item.split('=', 1)
        got = kv.get(f'{arch}.{key}')
        if key == 'nextn_predict_layers' and not got:
            no_mtp = True
            report(False, f'no MTP layer in this file ({arch}.{key} {"missing" if got is None else "= 0"})')
        elif got is None:
            report(False, f'{arch}.{key} missing (kernels expect {exp})')
        else:
            report(str(got) == exp, f'{arch}.{key} = {got}' + ('' if str(got) == exp else f' (kernels expect {exp})'))
    if prof.get('FORGE_CHECK_VOCAB'):
        toks = kv.get('tokenizer.ggml.tokens')
        n = len(toks) if isinstance(toks, list) else None
        exp = prof['FORGE_CHECK_VOCAB']
        report(str(n) == exp, f'vocabulary {n} tokens' + ('' if str(n) == exp else
                                                         f' (row-packed head and compact readback expect {exp})'))
    for rule in [] if source else prof.get('FORGE_CHECK_TYPES', '').split():
        pat, exp = rule.rsplit('=', 1)
        rx = re.compile(pat)
        hit = [(n, t) for n, _, t in tensors if rx.fullmatch(n)]
        if not hit:
            bad_types += 1
            report(False, f'{pat}: no tensor matches')
            continue
        wrong = [(n, t) for n, t in hit if t != exp]
        if wrong:
            bad_types += 1
            kinds = sorted({t for _, t in wrong})
            report(False, f'{pat}: {len(wrong)}/{len(hit)} tensors not {exp} ({", ".join(kinds)}), e.g. {wrong[0][0]}')
        else:
            report(True, f'{pat}: {len(hit)} tensors {exp}')
    mtp = f'blk.{kv.get(f"{arch}.block_count", 41) - 1}.ffn_gate_inp.weight'
    router = next((t for n, _, t in tensors if n == mtp), 'F32')
    if not source and not no_mtp and router != 'F32':
        print(f'  [--] {mtp} is {router}, usual in public GGUFs: the MoE block of the MTP draft step runs on stock '
              'kernels. Nothing to do.')
    if bad:
        print(f'{bad} check(s) differ.')
    if no_mtp:
        print('No MTP layer: llama-server exits at start ("failed to create MTP context") unless you pass --mtp 0 to '
              'serve.sh, which is slower. Requantizing does not add the layer: get a GGUF that has it (see the README).')
    if bad_types:
        print(f'Tensor types: those windows run on stock kernels. forge/scripts/quantize.sh {want} gives the types the '
              'fused kernels need.')
    if bad - bad_types - no_mtp:
        print('Shapes: the fused kernels do not fit this model, it runs on stock kernels (docs/m40forge/ADDING-A-MODEL.md).')
    if not bad:
        print('all checks pass')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
