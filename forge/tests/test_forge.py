#!/usr/bin/env python3
"""Tests of the forge scripts. No GPU, no CUDA, no model weights: nvidia-smi, llama-server and the GGUF files are stand-ins.

    python3 forge/tests/test_forge.py [-v]

With FORGE_TEST_BIN=<dir with llama-server and llama-quantize> (a CPU build is enough) the real llama-server also has to
accept every launch flag of the profiles. Stdlib only.
"""
import http.server
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SERVE = os.path.join(ROOT, 'forge', 'scripts', 'serve.sh')
QUANTIZE = os.path.join(ROOT, 'forge', 'scripts', 'quantize.sh')
BUILD = os.path.join(ROOT, 'forge', 'scripts', 'build.sh')
CHECK = os.path.join(ROOT, 'forge', 'scripts', 'check-model.py')
BENCH = os.path.join(ROOT, 'forge', 'bench', 'bench.py')
LONGCTX = os.path.join(ROOT, 'forge', 'bench', 'longctx.py')
WRAPPER = os.path.join(ROOT, 'forge', 'integration', 'ollama', 'llama-server.wrapper')
MODELS = os.path.join(ROOT, 'forge', 'models')
PROFILES = sorted(f[:-4] for f in os.listdir(MODELS) if f.endswith('.env'))

M40 = '1, GPU-fake-m40, Tesla M40 24GB, 24000'
M40_12GB = '1, GPU-fake-m40, Tesla M40, 12100'
GTX = '0, GPU-fake-1080ti, NVIDIA GeForce GTX 1080 Ti, 11000'
GTX_BUSY = '0, GPU-fake-1080ti, NVIDIA GeForce GTX 1080 Ti, 3000'
GGML = {'F32': 0, 'F16': 1, 'Q4_0': 2, 'Q8_0': 8, 'Q5_K': 13, 'BF16': 30}


def profile(name):
    prof = {}
    with open(os.path.join(MODELS, name + '.env'), encoding='utf-8') as f:
        for line in f:
            if re.match(r'\s*(#|$)', line):
                continue
            k, v = line.rstrip('\n').split('=', 1)
            prof[k] = v[1:-1] if len(v) >= 2 and v[0] == v[-1] == '"' else v
    return prof


def write_exec(path, text):
    with open(path, 'w', encoding='utf-8') as f:
        f.write(text)
    os.chmod(path, 0o755)


def recipe_type(prof, name):
    """The type quantize.sh gives a tensor: llama-quantize takes the first matching --tensor-type rule."""
    if name.endswith('ffn_gate_inp.weight'):
        return 'F32'        # llama-quantize never quantizes the router
    for rule in prof['FORGE_QUANT_TENSOR_TYPES'].split():
        pat, t = rule.rsplit('=', 1)
        if re.search(pat, name):
            return t.upper()
    return prof['FORGE_QUANT_TYPE']


def write_gguf(path, prof, types=None, skip_kv=()):
    """A GGUF header (no tensor data) with the hyperparameters and vocabulary size of a profile and its recipe's types."""
    def s(t):
        return struct.pack('<Q', len(t)) + t.encode()

    arch = prof['FORGE_ARCH']
    kv = [s('general.architecture') + struct.pack('<I', 8) + s(arch)]
    for item in prof['FORGE_CHECK_KV'].split():
        k, v = item.split('=')
        if k in skip_kv:
            continue
        kv.append(s(f'{arch}.{k}') + struct.pack('<II', 4, int(v)))
    n = int(prof['FORGE_CHECK_VOCAB'])
    kv.append(s('tokenizer.ggml.tokens') + struct.pack('<IIQ', 9, 8, n) + s('x') * n)
    names = ['ffn_gate_exps', 'ffn_up_exps', 'ffn_down_exps', 'ffn_gate_shexp', 'ffn_up_shexp', 'ffn_down_shexp',
             'ffn_gate_inp', 'ssm_out', 'hc_attn_up', 'hc_attn_down_inject', 'hc_ffn_up', 'hc_ffn_down_inject']
    names = [f'blk.{b}.{t}.weight' for b in (0, 39, 40) for t in names] + ['output.weight']     # blk.40: MTP layer
    tensors = [(name, (types or {}).get(name) or recipe_type(prof, name)) for name in names]
    with open(path, 'wb') as f:
        f.write(b'GGUF' + struct.pack('<IQQ', 3, len(tensors), len(kv)) + b''.join(kv))
        for name, t in tensors:
            f.write(s(name) + struct.pack('<IQQIQ', 2, 32, 32, GGML[t], 0))


class ForgeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='forge-test-')
        self.addCleanup(shutil.rmtree, self.tmp)
        self.fake = os.path.join(self.tmp, 'fake-bin')
        os.mkdir(self.fake)
        self.model = os.path.join(self.tmp, 'model.gguf')
        open(self.model, 'w').close()

    def run_cmd(self, *cmd, gpus=(GTX, M40), env=None, rc=0):
        write_exec(os.path.join(self.fake, 'nvidia-smi'), '#!/bin/sh\ncat <<EOF\n' + '\n'.join(gpus) + '\nEOF\n')
        e = {k: v for k, v in os.environ.items() if not re.match(r'(FORGE|GGML|LLAMA|CUDA|M40FORGE)_', k)}
        e['PATH'] = self.fake + os.pathsep + e['PATH']
        e.update(env or {})
        p = subprocess.run(cmd, env=e, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120)
        if rc is not None:
            self.assertEqual(p.returncode, rc, f'{cmd}\n--- stdout\n{p.stdout}\n--- stderr\n{p.stderr}')
        return p

    def dry(self, model_profile, *args, **kw):
        """serve.sh --dry-run -> (environment dict, command line, stderr)"""
        p = self.run_cmd(SERVE, model_profile, '--model', self.model, '--dry-run', *args, **kw)
        env_part, cmd = p.stdout.split('# command\n')
        env = dict(line.split('=', 1) for line in env_part.splitlines() if not line.startswith('#'))
        return env, cmd, p.stderr

    # ------------------------------------------------------------ serve.sh
    def test_two_cards(self):
        for name in PROFILES:
            with self.subTest(name):
                prof = profile(name)
                env, cmd, _ = self.dry(name)
                self.assertEqual(env['CUDA_VISIBLE_DEVICES'], 'GPU-fake-1080ti,GPU-fake-m40')    # 1080 Ti first
                self.assertEqual(env['CUDA_DEVICE_ORDER'], 'PCI_BUS_ID')
                self.assertEqual(env['GGML_CUDA_OCCAMY_PASCAL'], '1')
                self.assertIn('-sm layer -ts ' + prof.get('FORGE_SPLIT', '35,65').replace(',', '\\,'), cmd)
                self.assertIn('--host 127.0.0.1 --port 8080', cmd)
                mtp = prof.get('FORGE_MTP', '0')
                self.assertIn('--spec-type none' if mtp == '0' else '--spec-draft-n-max ' + mtp, cmd)
                for k, v in prof.items():
                    if k.startswith(('GGML_', 'LLAMA_')):
                        self.assertEqual(env.get(k), v, k)

    def test_m40_alone(self):
        for kw in ({'gpus': (GTX_BUSY, M40)}, {'gpus': (M40,)}):
            env, cmd, _ = self.dry('qwen35moe', **kw)
            self.assertEqual(env['CUDA_VISIBLE_DEVICES'], 'GPU-fake-m40')
            self.assertNotIn('GGML_CUDA_OCCAMY_PASCAL', env)
            self.assertNotIn(' -ts ', cmd)
        env, _, _ = self.dry('qwen35moe', '--gpus', 'm40')
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], 'GPU-fake-m40')

    def test_gpu_errors_and_override(self):
        serve = (SERVE, 'qwen35moe', '--model', self.model, '--dry-run')
        self.assertIn('FORGE_GPU_M40', self.run_cmd(*serve, gpus=(GTX,), rc=1).stderr)
        self.assertIn('no GTX 1080 Ti', self.run_cmd(*serve, '--gpus', 'm40+1080ti', gpus=(M40,), rc=1).stderr)
        env, _, _ = self.dry('qwen35moe', '--gpus', 'm40+1080ti', gpus=(),
                             env={'FORGE_GPU_M40': '1', 'FORGE_GPU_GTX1080TI': '0'})
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '0,1')

    def test_small_m40(self):
        """The weights do not fit the 12 GB M40, alone or with 65 % of them: a warning, not an error."""
        with open(self.model, 'wb') as f:
            f.truncate(20 * 2**30)      # sparse
        for gpus in ((M40_12GB,), (GTX, M40_12GB)):
            self.assertIn('it may not fit (12 GB M40?', self.dry('qwen35moe', gpus=gpus)[2])
        for gpus in ((M40,), (GTX, M40)):
            self.assertNotIn('warning', self.dry('qwen35moe', gpus=gpus)[2])

    def test_full_attention(self):
        # the approximation loses facts from the older context (docs/m40forge/RESULTS.md, "Long context")
        self.assertEqual(profile('qwen35moe')['GGML_CUDA_OCCAMY_FA_SPARSE'], '0')

    def test_caller_environment_wins(self):
        env, _, _ = self.dry('qwen4exp', env={'GGML_CUDA_OCCAMY_MOE_Q4': '0'})
        self.assertEqual(env['GGML_CUDA_OCCAMY_MOE_Q4'], '0')

    def test_options(self):
        env, cmd, _ = self.dry('qwen35moe', '--mtp', '0', '--slots', '2', '--ctx', '8192', '--port', '8099', '--split',
                               '30,70', '--', '--api-key', 'x')
        self.assertIn('--spec-type none', cmd)
        self.assertNotIn('draft-mtp', cmd)
        self.assertIn('-c 8192 -np 2', cmd)
        self.assertIn('--port 8099', cmd)
        self.assertIn('-ts 30\\,70', cmd)
        self.assertTrue(cmd.rstrip().endswith('--api-key x'))
        self.assertEqual(env['GGML_CUDA_MAXWELL_GRAPHS'], '0')      # CUDA graphs are single-slot
        self.run_cmd(SERVE, 'qwen35moe', '--model', self.model, '--no-such-option', rc=1)
        self.run_cmd(SERVE, 'no-such-profile', '--model', self.model, rc=1)

    def test_profile_is_data(self):
        """No value of a profile is run as code. bash arithmetic ([[ $x -ge 1 ]]) would run the $(...) in this one."""
        ran = os.path.join(self.tmp, 'ran')
        path = os.path.join(self.tmp, 'other.env')
        for name in PROFILES:
            keys = [k for k in profile(name) if k.startswith('FORGE_')] + ['GGML_X', 'LLAMA_X']
            for key in keys:
                with self.subTest(name, key=key):
                    with open(os.path.join(MODELS, name + '.env'), encoding='utf-8') as f:
                        lines = [line for line in f if not line.startswith(key + '=')]
                    with open(path, 'w', encoding='utf-8') as f:
                        f.writelines(lines + [f'{key}=BASH_VERSINFO[$(touch {ran};echo 0)]\n'])
                    self.run_cmd(SERVE, path, '--model', self.model, '--dry-run', rc=None)
                    self.run_cmd(QUANTIZE, path, 'in.gguf', 'out.gguf', '--dry-run', rc=None)
                    if os.path.exists(ran):
                        os.remove(ran)
                        self.fail(f'the value of {key} was executed')
        err = self.run_cmd(SERVE, 'qwen35moe', '--model', self.model, '--dry-run', rc=1,
                           env={'FORGE_MIN_FREE_MIB_GTX1080TI': '9 GB'}).stderr
        self.assertIn('FORGE_MIN_FREE_MIB_GTX1080TI must be a number', err)

    def test_unknown_free_memory(self):
        env, _, err = self.dry('qwen35moe', gpus=(GTX.replace('11000', '[N/A]'), M40))
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], 'GPU-fake-m40')
        self.assertIn('unknown MiB free', err)
        self.assertNotIn('syntax error', err)

    def test_debug_switch_is_unset(self):
        """Any value of GGML_CUDA_OCCAMY_DEBUG, even 0, turns the slow debug log on: serve.sh has to remove it."""
        write_exec(os.path.join(self.fake, 'llama-server'), '#!/bin/sh\necho "debug=${GGML_CUDA_OCCAMY_DEBUG-unset}"\n')
        args = (SERVE, 'qwen35moe', '--model', self.model, '--bin', self.fake)
        env = {'GGML_CUDA_OCCAMY_DEBUG': '0'}
        self.assertEqual(self.run_cmd(*args, env=env).stdout, 'debug=unset\n')
        self.assertEqual(self.run_cmd(*args, env={**env, 'FORGE_KEEP_DEBUG': '1'}).stdout, 'debug=0\n')

    def test_draft_vocab(self):
        env, _, err = self.dry('qwen4exp')
        self.assertNotIn('LLAMA_MTP_DRAFT_VOCAB', env)
        self.assertIn('scripts/qwen4/draft_vocab.py', err)
        path = os.path.join(self.tmp, profile('qwen4exp')['FORGE_DRAFT_VOCAB_NAME'])
        open(path, 'w').close()
        self.assertEqual(self.dry('qwen4exp')[0]['LLAMA_MTP_DRAFT_VOCAB'], path)

    def test_model_path_alias(self):
        alias = os.path.join(self.tmp, 'alias.gguf')
        env = {'FORGE_MODEL_PATH_ALIAS': alias}
        _, cmd, err = self.dry('qwen35moe', env=env)
        self.assertIn(f'-m {self.model} ', cmd)
        self.assertIn('slim MTP draft graph off', err)
        os.symlink(self.model, alias)
        _, cmd, err = self.dry('qwen35moe', env=env)
        self.assertIn(f'-m {alias} ', cmd)
        self.assertNotIn('slim MTP draft graph off', err)

    # ------------------------------------------------------------ quantize.sh, check-model.py
    def test_quantize(self):
        for name in PROFILES:
            with self.subTest(name):
                prof = profile(name)
                cmd = self.run_cmd(QUANTIZE, name, 'in.gguf', 'out.gguf', '--dry-run', '--threads', '3').stdout
                self.assertTrue(cmd.rstrip().endswith(f'in.gguf out.gguf {prof["FORGE_QUANT_TYPE"]} 3'), cmd)
                self.assertIn(prof.get('FORGE_QUANT_FLAGS', ''), cmd)
                self.assertEqual(cmd.count('--tensor-type '), len(prof.get('FORGE_QUANT_TENSOR_TYPES', '').split()))
        cmd = self.run_cmd(QUANTIZE, 'qwen4exp', 'in.gguf', 'out.gguf', '--dry-run', '--set', r'blk\.40\.=q4_0').stdout
        self.assertIn('=q4_0', cmd)
        self.assertNotIn('=q5_k', cmd)      # replaced, not added

    def test_check_model(self):
        path = os.path.join(self.tmp, 'header.gguf')
        for name in ('qwen35moe', 'qwen4exp'):      # the tensor names in write_gguf are theirs
            with self.subTest(name):
                write_gguf(path, profile(name))
                out = self.run_cmd(sys.executable, '-I', CHECK, 'auto', path).stdout
                self.assertIn(f'profile {name} ', out)
                self.assertIn('all checks pass', out)
                write_gguf(path, profile(name), {'blk.0.ffn_up_shexp.weight': 'Q8_0'})
                out = self.run_cmd(sys.executable, '-I', CHECK, name, path, rc=1).stdout
                self.assertIn('1 check(s) differ', out)
                self.assertIn('quantize.sh ' + name, out)
                self.run_cmd(sys.executable, '-I', CHECK, '--source', name, path)       # types do not matter in a source
                write_gguf(path, profile(name), skip_kv=('nextn_predict_layers',))
                for args in (('auto', path), ('--source', 'auto', path)):
                    out = self.run_cmd(sys.executable, '-I', CHECK, *args, rc=1).stdout
                    self.assertIn('--mtp 0', out)
                    self.assertNotIn('quantize.sh', out)        # requantizing does not add the MTP layer
        write_gguf(path, profile('qwen35moe'), {'blk.40.ffn_gate_inp.weight': 'BF16'})      # as in public GGUFs
        out = self.run_cmd(sys.executable, '-I', CHECK, 'auto', path).stdout
        self.assertIn('Nothing to do', out)
        self.assertIn('all checks pass', out)

    # ------------------------------------------------------------ build.sh
    def test_build_compiler(self):
        """The gcc that build.sh picks for a CUDA version, and its errors. nvcc, cmake and the compilers are stand-ins."""
        for v in (11, 12, 13, 14):
            write_exec(os.path.join(self.fake, f'gcc-{v}'), f'#!/bin/sh\necho {v}\n')
            write_exec(os.path.join(self.fake, f'g++-{v}'), '#!/bin/sh\n')

        def build(cuda, rc=0, cmake='3.28.3', **env):
            write_exec(os.path.join(self.fake, 'nvcc'), f'#!/bin/sh\necho "Cuda compilation tools, release {cuda}, V{cuda}.1"\n')
            write_exec(os.path.join(self.fake, 'cmake'), f'#!/bin/sh\necho "cmake version {cmake}"\n')
            return self.run_cmd(BUILD, '--build', os.path.join(self.tmp, 'build'), '--no-check', rc=rc, env=env).stderr

        for cuda, gcc in (('12.0', 12), ('12.3', 12), ('12.4', 13), ('12.8', 13)):
            self.assertIn(f'CUDA {cuda}, gcc-{gcc} (gcc {gcc})', build(cuda))
        self.assertIn('accepts gcc <= 12', build('12.0', rc=1, CC='gcc-13'))
        self.assertIn('accepts gcc <= 13', build('12.4', rc=1, CC='gcc-14'))
        build('12.8', CC='gcc-14')
        self.assertIn('needs CUDA 12.x', build('13.0', rc=1))
        self.assertIn('too old', build('12.4', rc=1, cmake='3.16.3'))

    # ------------------------------------------------------------ Ollama wrapper
    def test_ollama_wrapper(self):
        lib = os.path.join(self.tmp, 'ollama')
        os.mkdir(lib)
        shutil.copy(WRAPPER, os.path.join(lib, 'llama-server'))
        write_exec(os.path.join(lib, 'llama-server.real'), '#!/bin/sh\necho REAL "$@"\n')
        write_exec(os.path.join(self.fake, 'llama-server'), '#!/bin/sh\necho FORGE "$@"\n')
        blob = os.path.join(lib, 'sha256-' + '0' * 64)
        other = os.path.join(lib, 'sha256-' + '1' * 64)
        os.link(self.model, blob)           # same inode as the registered GGUF
        open(other, 'w').close()
        conf = os.path.join(self.tmp, 'ollama.conf')
        with open(conf, 'w') as f:
            f.write(f'# comment\nFORGE_ROOT={ROOT}\nFORGE_BIN={self.fake}\nmodel qwen4exp {self.model} --gpus m40 --mtp 2\n')
        env = {'M40FORGE_OLLAMA_CONF': conf}
        start = os.path.join(lib, 'llama-server')
        out = self.run_cmd(start, '--model', blob, '--port', '1234', '-c', '4096', env=env).stdout
        self.assertTrue(out.startswith(f'FORGE --model {self.model} --port 1234 -c 4096 '), out)
        self.assertIn('--load-mode mmap', out)
        self.assertIn('--spec-draft-n-max 2', out)
        self.assertNotIn(' -ts ', out)
        out = self.run_cmd(start, '--model', other, '--port', '1234', env=env).stdout
        self.assertEqual(out, f'REAL --model {other} --port 1234\n')
        for text in (f'FORGE_ROOT={ROOT}\r\nFORGE_BIN={self.fake}\r\nmodel qwen4exp {self.model}\r\n',     # CRLF
                     f'FORGE_ROOT={ROOT}\r\nFORGE_BIN={self.fake}\r\nmodel qwen4exp {self.model} --mtp 2\r\n',
                     f'FORGE_ROOT={ROOT}\nFORGE_BIN={self.fake}\nmodel qwen4exp {self.model}',                # no last newline
                     f'model qwen4exp {self.model}\nFORGE_BIN={self.fake}\nFORGE_ROOT={ROOT}'):
            with open(conf, 'w', newline='') as f:
                f.write(text)
            with self.subTest(conf=text):
                out = self.run_cmd(start, '--model', blob, '--port', '1234', env=env).stdout
                self.assertTrue(out.startswith(f'FORGE --model {self.model} --port 1234 '), out)
                self.assertNotIn('\r', out)
        with open(conf, 'w') as f:
            f.write(f'FORGE_ROOT={self.tmp}/unreachable\nmodel qwen4exp {self.model}\n')
        p = self.run_cmd(start, '--model', blob, env=env)
        self.assertTrue(p.stdout.startswith('REAL '), p.stdout)
        self.assertIn("using Ollama's own llama-server", p.stderr)     # not silently
        env['M40FORGE_OLLAMA_CONF'] = os.path.join(self.tmp, 'missing.conf')
        self.assertTrue(self.run_cmd(start, '--model', blob, env=env).stdout.startswith('REAL '))

    # ------------------------------------------------------------ bench.py
    def test_bench(self):
        seen = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                seen.append((self.path, body))
                res = json.dumps({'choices': [{'message': {'content': 'ok'}}],
                                  'timings': {'predicted_per_second': 100.0, 'predicted_n': 400, 'prompt_per_second': 600.0,
                                              'prompt_n': 7600, 'draft_n': 10, 'draft_n_accepted': 8}}).encode()
                self.send_response(200)
                self.send_header('Content-Length', str(len(res)))
                self.end_headers()
                self.wfile.write(res)

            def log_message(self, *a):
                pass

        srv = http.server.HTTPServer(('127.0.0.1', 0), Handler)
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        text = os.path.join(self.tmp, 'text.txt')
        with open(text, 'w') as f:
            f.write('some words ' * 50)
        out = self.run_cmd(sys.executable, '-I', BENCH, '--url', f'http://127.0.0.1:{srv.server_port}', '--runs', '2',
                           '--prefill-file', text).stdout
        self.assertIn('median tok/s: greedy/prose_de 100.0, greedy/code 100.0, greedy/json 100.0, sampling/prose_de 100.0, '
                      'prefill 600', out)
        self.assertEqual(len(seen), 1 + 3 * 2 + 2 + 2)
        self.assertEqual({p for p, _ in seen}, {'/v1/chat/completions'})

    def test_longctx(self):
        # a server that reads the whole prompt, but forgets the code of the first locker it is asked for
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                if self.path == '/tokenize':
                    res = {'tokens': body['content'].split()}
                else:
                    prompt, out = body['prompt'], 'ok'
                    question = re.search(r'codes of these lockers: (.*?)\?', prompt)
                    if question:
                        codes = dict(re.findall(r'code of locker (\w+) is (\d+)', prompt))
                        names = question.group(1).split(', ')
                        out = '\n'.join(f'{n}: {codes[n]}' for n in names[1:])
                    elif 'word for word' in prompt:
                        out = re.search(r'\[PASSAGE K7\] (.*?) \[END OF K7\]', prompt).group(1)
                    res = {'content': out, 'timings': {'predicted_per_second': 100.0}}
                res = json.dumps(res).encode()
                self.send_response(200)
                self.send_header('Content-Length', str(len(res)))
                self.end_headers()
                self.wfile.write(res)

            def log_message(self, *a):
                pass

        srv = http.server.HTTPServer(('127.0.0.1', 0), Handler)
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        text = os.path.join(self.tmp, 'text.txt')
        with open(text, 'w') as f:
            f.write('\n\n'.join(f'Paragraph {i} ' + 'has some more words ' * 30 for i in range(60)))
        args = (sys.executable, '-I', LONGCTX, '--url', f'http://127.0.0.1:{srv.server_port}', '--runs', '1', '--sizes',
                '0,4000', '--text')
        out = self.run_cmd(*args, text).stdout.splitlines()
        self.assertEqual(out[1].split(), ['0', '100.0', '100.0', '-', '-'])
        self.assertEqual(out[2].split(), ['4000', '100.0', '100.0', '27/30', '100', '%'])
        self.assertIn('too little text', self.run_cmd(*args, '/no/such/file', rc=1).stderr)

    def test_bench_errors(self):
        srv = http.server.HTTPServer(('127.0.0.1', 0), http.server.BaseHTTPRequestHandler)
        port = srv.server_port
        srv.server_close()      # nobody listens there now
        args = (sys.executable, '-I', BENCH, '--url', f'http://127.0.0.1:{port}', '--prefill-file')
        err = self.run_cmd(*args, BENCH, rc=1).stderr
        self.assertIn('start the server first', err)
        self.assertNotIn('Traceback', err)
        self.assertIn('no text for the prefill test', self.run_cmd(*args, '/no/such/file', rc=1).stderr)

    # ------------------------------------------------------------ real binaries (optional)
    @unittest.skipUnless(os.environ.get('FORGE_TEST_BIN'), 'FORGE_TEST_BIN not set')
    def test_llama_server_accepts_profile_flags(self):
        real = os.path.abspath(os.environ['FORGE_TEST_BIN'])
        for name in PROFILES:
            for mtp in ('0', '1'):
                with self.subTest(name, mtp=mtp):
                    # --help is parsed like every other argument: an unknown flag or a bad value before it is an error
                    args = (SERVE, name, '--model', self.model, '--bin', real, '--mtp', mtp, '--', '--help')
                    self.assertIn('--spec-draft-n-max', self.run_cmd(*args).stdout)
                    self.run_cmd(*args[:-1], '--no-such-flag', '--help', rc=1)


if __name__ == '__main__':
    unittest.main()
