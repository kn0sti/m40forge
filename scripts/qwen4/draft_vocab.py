#!/usr/bin/env python3
# Token list for the reduced MTP draft head (LLAMA_MTP_DRAFT_VOCAB=<list>), stdlib only.
# Keeps tokens whose text is Latin script (with accents, umlauts, sharp s), digits, ASCII punctuation and code
# characters, common typographic punctuation and white space; plus all control / user-defined tokens and single bytes.
# Reads only the metadata of the first shard. Usage: python3 -I draft_vocab.py MODEL-00001-of-0000N.gguf -o list.txt [--bin list.bin]
import argparse
import struct
import sys
import unicodedata

T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR, T_U64, T_I64, T_F64 = range(13)
SCALAR = {T_U8: 'B', T_I8: 'b', T_U16: 'H', T_I16: 'h', T_U32: 'I', T_I32: 'i', T_F32: 'f', T_BOOL: '?',
          T_U64: 'Q', T_I64: 'q', T_F64: 'd'}
WANT = {'tokenizer.ggml.model', 'tokenizer.ggml.tokens', 'tokenizer.ggml.token_type'}
NORMAL, UNKNOWN, CONTROL, USER_DEFINED, UNUSED, BYTE = 1, 2, 3, 4, 5, 6


def read_meta(path):
    meta = {}
    with open(path, 'rb') as f:
        def raw(n):
            b = f.read(n)
            if len(b) != n:
                raise EOFError('truncated gguf')
            return b

        def u32():
            return struct.unpack('<I', raw(4))[0]

        def u64():
            return struct.unpack('<Q', raw(8))[0]

        def string():
            return raw(u64()).decode('utf-8', errors='surrogateescape')

        def value(t, keep):
            if t == T_STR:
                return string()
            if t in SCALAR:
                fmt = '<' + SCALAR[t]
                return struct.unpack(fmt, raw(struct.calcsize(fmt)))[0]
            if t == T_ARR:
                et, n = u32(), u64()
                if et in SCALAR:
                    size = struct.calcsize(SCALAR[et])
                    if not keep:
                        f.seek(n * size, 1)
                        return None
                    return list(struct.unpack('<%d%s' % (n, SCALAR[et]), raw(n * size)))
                return [value(et, keep) for _ in range(n)]
            raise ValueError('unknown gguf type %d' % t)

        if raw(4) != b'GGUF':
            raise ValueError('%s is not a gguf file' % path)
        if u32() < 2:
            raise ValueError('gguf v1 is not supported')
        u64()  # tensor count
        for _ in range(u64()):
            key = string()
            v = value(u32(), key in WANT)
            if key in WANT:
                meta[key] = v
    return meta


def byte_decoder():
    # inverse of the GPT-2 byte-level BPE alphabet
    bs = list(range(ord('!'), ord('~') + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def allowed(ch, ascii_only):
    o = ord(ch)
    if o < 0x80:
        return 0x20 <= o < 0x7F or ch in '\t\n\r\x0b\x0c'
    if ascii_only:
        return False
    if 0x0300 <= o <= 0x036F or 0x00A0 <= o <= 0x00BF or o in (0xD7, 0xF7):
        return True  # combining accents, Latin-1 punctuation and signs
    if 0x2010 <= o <= 0x2027 or 0x2030 <= o <= 0x205E or o == 0x20AC:
        return True  # typographic quotes, dashes, ellipsis, per mille, euro
    if unicodedata.category(ch)[0] == 'Z':
        return True
    return unicodedata.name(ch, '').startswith('LATIN ')


def main():
    ap = argparse.ArgumentParser(description='token list for LLAMA_MTP_DRAFT_VOCAB')
    ap.add_argument('model', help='gguf file (first shard of a split model)')
    ap.add_argument('-o', '--out', help='text list, one id per line')
    ap.add_argument('--bin', help='also write the ids as raw int32 little endian')
    ap.add_argument('--ascii', action='store_true', help='ASCII text only (no Latin letters beyond a-z)')
    args = ap.parse_args()

    meta = read_meta(args.model)
    tokens = meta.get('tokenizer.ggml.tokens')
    if not tokens:
        sys.exit('no tokenizer.ggml.tokens in %s' % args.model)
    types = meta.get('tokenizer.ggml.token_type') or [NORMAL] * len(tokens)
    model = meta.get('tokenizer.ggml.model', '')
    dec = byte_decoder() if model == 'gpt2' else None

    keep = []
    count = {'text': 0, 'special': 0, 'byte': 0, 'other': 0, 'unused': 0}
    for i, (tok, tt) in enumerate(zip(tokens, types)):
        if tt in (CONTROL, USER_DEFINED):
            keep.append(i)
            count['special'] += 1
            continue
        if tt == UNUSED:
            count['unused'] += 1
            continue
        if tt == BYTE:
            keep.append(i)
            count['byte'] += 1
            continue
        if dec is not None:
            if not all(c in dec for c in tok):
                count['other'] += 1
                continue
            data = bytes(dec[c] for c in tok)
        else:
            data = tok.replace('\u2581', ' ').encode('utf-8', errors='surrogateescape')
        try:
            text = data.decode('utf-8')
        except UnicodeDecodeError:
            # a piece of a multi-byte character: keep only the single bytes as fallback
            if len(data) == 1:
                keep.append(i)
                count['byte'] += 1
            else:
                count['other'] += 1
            continue
        if text and all(allowed(c, args.ascii) for c in text):
            keep.append(i)
            count['text'] += 1
        else:
            count['other'] += 1

    n = len(tokens)
    head = ('# draft vocab: %d of %d tokens (%.1f %%), text %d, special %d, byte %d, dropped %d, unused %d, mode %s\n'
            % (len(keep), n, 100.0 * len(keep) / n, count['text'], count['special'], count['byte'], count['other'],
               count['unused'], 'ascii' if args.ascii else 'latin'))
    sys.stdout.write(head)
    if args.out:
        with open(args.out, 'w') as f:
            f.write(head)
            f.write(''.join('%d\n' % i for i in keep))
    if args.bin:
        with open(args.bin, 'wb') as f:
            f.write(struct.pack('<%di' % len(keep), *keep))


if __name__ == '__main__':
    main()
