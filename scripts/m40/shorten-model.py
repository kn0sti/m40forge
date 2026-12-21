#!/usr/bin/env python3
# Shortened test model for single-card checks (stdlib only, no gguf-py/numpy).
# Keeps blk.0 .. blk.<k-1>, the MTP block(s) (renamed to follow them), embeddings, output norm and head; all other
# metadata stays byte-identical. Per-layer arrays (length == block_count) are cut the same way.
# qwen35moe 35B-A3B: k=8 keeps 6 GDN + 2 attention layers (3, 7) + MTP, about 5 GB -> fits a GTX 1080 Ti alone.
# qwen4exp: same cut; short arrays (ple.layers) stay as they are, so keep k > the PLE layer index. Split files: merge first.
# Usage: python3 -I shorten-model.py IN.gguf OUT.gguf --layers 8
import argparse
import struct
import sys

T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR, T_U64, T_I64, T_F64 = range(13)
SCALAR = {T_U8: 'B', T_I8: 'b', T_U16: 'H', T_I16: 'h', T_U32: 'I', T_I32: 'i', T_F32: 'f', T_BOOL: '?',
          T_U64: 'Q', T_I64: 'q', T_F64: 'd'}


class Reader:
    def __init__(self, f):
        self.f = f

    def raw(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError('truncated gguf')
        return b

    def u32(self):
        return struct.unpack('<I', self.raw(4))[0]

    def u64(self):
        return struct.unpack('<Q', self.raw(8))[0]

    def string(self):
        return self.raw(self.u64()).decode('utf-8')

    def value(self, t):
        if t in SCALAR:
            return struct.unpack('<' + SCALAR[t], self.raw(struct.calcsize(SCALAR[t])))[0]
        if t == T_STR:
            return self.string()
        if t == T_ARR:
            et, n = self.u32(), self.u64()
            return (et, [self.value(et) for _ in range(n)])
        raise ValueError(f'unknown gguf value type {t}')


def w_string(s):
    b = s.encode('utf-8')
    return struct.pack('<Q', len(b)) + b


def w_value(t, v):
    if t in SCALAR:
        return struct.pack('<' + SCALAR[t], v)
    if t == T_STR:
        return w_string(v)
    if t == T_ARR:
        et, items = v
        return struct.pack('<IQ', et, len(items)) + b''.join(w_value(et, x) for x in items)
    raise ValueError(f'unknown gguf value type {t}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inp')
    ap.add_argument('out')
    ap.add_argument('--layers', type=int, default=8, help='number of leading main layers to keep')
    a = ap.parse_args()

    with open(a.inp, 'rb') as f:
        r = Reader(f)
        if r.raw(4) != b'GGUF':
            sys.exit('not a gguf file')
        version = r.u32()
        n_tensors, n_kv = r.u64(), r.u64()
        kvs = []
        for _ in range(n_kv):
            key = r.string()
            t = r.u32()
            kvs.append([key, t, r.value(t)])
        infos = []
        for _ in range(n_tensors):
            name = r.string()
            nd = r.u32()
            dims = [r.u64() for _ in range(nd)]
            ttype = r.u32()
            off = r.u64()
            infos.append([name, dims, ttype, off])
        header_end = f.tell()
        f.seek(0, 2)
        file_size = f.tell()

    kv = {k: (t, v) for k, t, v in kvs}
    if kv.get('split.count', (T_U16, 1))[1] > 1:
        sys.exit('split gguf (split.count > 1): merge it first, llama-gguf-split --merge FIRST-SHARD.gguf OUT.gguf')
    arch = kv['general.architecture'][1]
    align = kv.get('general.alignment', (T_U32, 32))[1]
    n_all = kv[f'{arch}.block_count'][1]
    nextn = kv.get(f'{arch}.nextn_predict_layers', (T_U32, 0))[1]
    n_main = n_all - nextn
    k = a.layers
    if not 0 < k <= n_main:
        sys.exit(f'--layers must be in 1..{n_main}')
    new_all = k + nextn
    old_of_new = list(range(k)) + list(range(n_main, n_all))   # new layer index -> old layer index
    new_of_old = {o: n for n, o in enumerate(old_of_new)}
    print(f'{arch}: block_count {n_all} (nextn {nextn}) -> {new_all}, keep layers 0..{k - 1}' +
          (f' + MTP {n_main}..{n_all - 1} as {k}..{new_all - 1}' if nextn else ''))

    for item in kvs:
        key, t, v = item
        if key == f'{arch}.block_count':
            item[2] = new_all
        elif t == T_ARR and len(v[1]) == n_all and not key.startswith('tokenizer.'):
            item[2] = (v[0], [v[1][o] for o in old_of_new])
            print(f'  per-layer array {key}: {n_all} -> {new_all}')

    data_start = (header_end + align - 1) // align * align
    order = sorted(range(len(infos)), key=lambda i: infos[i][3])
    chunk = {}   # tensor index -> bytes to copy (tensor data + its alignment padding)
    for j, i in enumerate(order):
        nxt = infos[order[j + 1]][3] if j + 1 < len(order) else file_size - data_start
        chunk[i] = nxt - infos[i][3]

    kept = []
    for i, (name, dims, ttype, off) in enumerate(infos):
        if name.startswith('blk.'):
            il = int(name.split('.')[1])
            if il not in new_of_old:
                continue
            name = f'blk.{new_of_old[il]}.' + name.split('.', 2)[2]
        kept.append((i, name, dims, ttype, off))

    new_off, pos = {}, 0
    for i, *_ in sorted(kept, key=lambda x: x[4]):
        new_off[i] = pos
        pos += chunk[i]
        pos = (pos + align - 1) // align * align

    hdr = bytearray(b'GGUF' + struct.pack('<IQQ', version, len(kept), len(kvs)))
    for key, t, v in kvs:
        hdr += w_string(key) + struct.pack('<I', t) + w_value(t, v)
    for i, name, dims, ttype, _ in kept:
        hdr += w_string(name) + struct.pack('<I', len(dims)) + b''.join(struct.pack('<Q', d) for d in dims)
        hdr += struct.pack('<IQ', ttype, new_off[i])
    hdr += b'\0' * ((-len(hdr)) % align)

    total = 0
    with open(a.inp, 'rb') as fi, open(a.out, 'wb') as fo:
        fo.write(hdr)
        for i, *_ in sorted(kept, key=lambda x: x[4]):
            assert fo.tell() == len(hdr) + new_off[i]
            fi.seek(data_start + infos[i][3])
            left = chunk[i]
            while left > 0:
                b = fi.read(min(left, 64 << 20))
                if not b:
                    sys.exit('unexpected end of input')
                fo.write(b)
                left -= len(b)
            total += chunk[i]
            pad = (-fo.tell()) % align
            fo.write(b'\0' * pad)
    print(f'{len(kept)}/{len(infos)} tensors, {total / 2**30:.2f} GiB tensor data -> {a.out}')


if __name__ == '__main__':
    main()
