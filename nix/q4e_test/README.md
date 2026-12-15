# nix/q4e_test

Examples of starting q4e — this tree's own engine for Qwen4-35B-A3B — the way
`nix/new_tests` on the `example-commit` branch did it for Strata's `strata launch`. Same shape, but
every step goes through this repository's `setup.sh` / `run.sh` and through the nix build.

**The models live in `/home/5dd578ff/shared/models`.** Nothing here runs fast from anywhere else:
that folder is where the model files have to be, so every script defaults to it
(`SCREAM_MODELS`, or `--models DIR`). Whatever is already there is kept, so a second run downloads
only what is missing.

| script | what it does | needs |
|---|---|---|
| `get_qwen4_35b.sh` | `setup.sh --model qwen4_35b --engine q4e --models /home/5dd578ff/shared/models`: Strata v0.2.9's server, the model (36 GB), the tokenizer, `profile.json` (four chats at once) and `profile-one.json` (one chat). The nix-built q4e is linked into `engine-q4e/build/q4e`, where `setup.sh` looks for it | network; no GPU to download |
| `run_q4e.sh` | starts the server in the background (`run.sh`, log in `DATA/logs/q4e_test.log`, pid in `DATA/q4e_test.pid`), waits for `/health` — the engine loads in about five minutes — then asks the smoke question and prints the answer | two Tesla P100, 64 GB of RAM |
| `end_service.sh` | stops that server and checks the cards are free with `nvidia-smi` | — |
| `protocol_test.sh` | `engine-q4e/serve/test_protocol.py` against the nix-built `q4e-mock`: the whole engine line protocol, no GPU, no model, a few seconds | nothing |

```console
$ nix develop
$ ./nix/q4e_test/protocol_test.sh          # 16 of 16 passed, on any machine
$ ./nix/q4e_test/get_qwen4_35b.sh          # the download; --check says what is still to do
$ ./nix/q4e_test/run_q4e.sh                # four chats at once, then the smoke question
$ ./nix/q4e_test/run_q4e.sh --config /home/5dd578ff/shared/models/qwen4-35b/profile-one.json
$ ./nix/q4e_test/end_service.sh
```

`run_q4e.sh`'s smoke question is the one `nix/new_tests/run_Qwen4_35b.sh` asks: *"Who is the 1st
president of the United States"*, greedy, and the answer must contain "george washington" with
`finish_reason` `stop`.

Overrides: `SCREAM_MODELS` (where the models are), `SCREAM_Q4E_DATA` (the run directory), `PORT`,
`HOST`, `STRATA_WAIT` (seconds to wait for `/health`, 900 by default), `STRATA_Q4E` (an engine other
than the nix build's), `STRATA_Q4E_MOCK` (a `q4e-mock` other than the nix build's).

The engine itself is `nix build .#q4e` (`.#q4e-titan` for Titan Xp and other GP102 cards, sm_61);
`nix flake check` runs `protocol_test.sh`'s test. See [../README.md](../README.md) for the packages
and [../../docs/Q4E.md](../../docs/Q4E.md) for what q4e is.
