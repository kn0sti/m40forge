# Security

## Reporting a problem

Please do not open a public issue. Use GitHub's private report form: **Security > Report a vulnerability**, or
[this link](https://github.com/kn0sti/m40forge/security/advisories/new). A command or file that shows the problem helps most.

m40forge is a spare-time project. There is no bounty and no guaranteed response time, and fixes go to `main` and the next
release only.

| Where the problem is | Where to report it |
|---|---|
| `forge/`, `scripts/m40/`, `scripts/qwen4/draft_vocab.py`, and code m40forge added or changed (listed in [docs/m40forge/KERNELS.md](docs/m40forge/KERNELS.md)) | here |
| An unmodified llama.cpp shows it too (GGUF loading, server, tokenizer, ...) | [llama.cpp](https://github.com/ggml-org/llama.cpp/security/policy); a note here is welcome so the fix can be backported |
| The upstream Maxwell kernels or the MTP runtime | [llamaxwell-35](https://github.com/average-user-887/llamaxwell-35), or here if you are not sure |

m40forge is based on llama.cpp b11552. Fixes made in llama.cpp after that tag are **not** included unless
[CHANGELOG.md](CHANGELOG.md) says so.

## Running it safely

- **The server has no password by default.** `serve.sh` listens on `127.0.0.1` only. If you open it with `--host`, set a
  key (`-- --api-key KEY`) and put it behind a VPN or a TLS proxy. Do not expose it to the internet directly.
- **Treat model files like programs.** A GGUF is parsed by C++ code. Use sources you trust, compare checksums, and run
  unknown files in a container or VM.
- **The Ollama wrapper runs what its config names.** `llama-server.wrapper` starts `forge/scripts/serve.sh` from the
  `FORGE_ROOT` in `/etc/m40forge/ollama.conf` as the Ollama service user. Keep the config, that checkout and the build
  writable only by root or yourself.
- **Profiles are data, not shell code.** `forge/models/*.env` and `forge/gpus/*.env` are read line by line and never
  evaluated, but they do set environment variables and llama-server arguments: read a profile from someone else first.

The general advice of llama.cpp on untrusted models, untrusted inputs, networks and several users on one machine applies
here too: [Using llama.cpp securely](https://github.com/ggml-org/llama.cpp/blob/b11552/SECURITY.md#using-llamacpp-securely).
