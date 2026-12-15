# Plan — ISTA's GSQ-RCO IQ3_S on q4e (q4e-only)

Goal: run `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (IQ3_S) on **q4e alone** —
model in `/home/5dd578ff/shared/models/gsq-rco/`, the 20.5B-param PLE table in
system RAM, same serving shape as today (port 8080, MTP `--mtp nextn`, spec 2,
lookup 15). One commit per milestone, on `add_nix_support`, each with its
evidence recorded.

## Invariants (do not break)

- The running q4e (PID 2616587, serves this session) is **never** killed or
  restarted without an explicit go-ahead. M4/M5 are user-orchestrated windows.
- No heavy parallel builds beside the loaded engine (15 GiB free against
  ~46 GiB RSS + 30 GiB shmem). Light, single-job checks only until a window.
- The live `profile.json` and its files are untouched; the IQ3_S run gets its
  own profile file.
- Every milestone below ends in a git commit whose message carries the evidence.

## Verified ground truth (2026-12-15)

- Shard 1 `Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf`,
  16,613,949,728 B. SHA-256 `4177fa7433d4f4d98a079d2520ae85316151ed883b2a2f2fd1ab05d18c2d73c6`
  — verified twice (download script, then re-verified here, 35 s).
  911 tensors, `general.architecture = qwen4exp`. **Does not contain**
  `per_layer_token_embd.weight` (the PLE table ships separately, by design).
- The 13 tensors whose types q4e lacks (exact names, from the header):
  - IQ1_M  (29): `blk.1.ffn_gate_exps.weight`, `blk.1.ffn_up_exps.weight`
  - IQ2_XXS(16): `blk.0.ffn_{gate,up}_exps.weight`, `blk.2.ffn_{gate,up}_exps.weight`
  - IQ2_XS (17): `blk.3.ffn_{gate,up}_exps.weight`
  - IQ2_S  (22): `blk.2.ffn_down_exps.weight`, `blk.4.ffn_{gate,up}_exps.weight`,
    `blk.22.ffn_{gate,up}_exps.weight`
- MTP: `blk.40.*` (30 tensors, incl. `nextn.*` and the BF16 indexer
  projections) is entirely Q4_K/F32/BF16 — all types q4e already supports.
  `--mtp nextn` needs no `Q4E_MTP_BLOB` grafting.
- PLE table — **decided and switched (M0, 2026-12-15): shard 2 = symlink to
  Unsloth's IQ4_NL table**, `/home/5dd578ff/shared/models/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf`
  (`per_layer_token_embd.weight [128, 160003584] IQ4_NL`, 11.8 GiB, already on
  disk; q4e's `iq4nl_row` reads it today — the running engine serves it).
  The identity check (`nix/q4e_test/table_identity.py`, 65,529 seeded rows,
  q4e's own row semantics) compared it against ISTA's BF16 table:
  Pearson r = 0.997103, median rel err 0.0913, worst row r 0.9951 —
  IQ4_NL quantization noise only, same weights. No Q8_0 download.
  ISTA's BF16 table (40,960,917,696 B, SHA-256 `7acac59c…f70ad49`, verified)
  stays on disk as the strata-split-2/mmap fallback; drop it after M5 passes.
  It is NOT for q4e: no `table_row` case and 38 GiB will not fit resident.
- Block sizes (QK=256): IQ2_XXS 66 B, IQ2_S 82 B, IQ1_M 56 B — confirmed via
  strata's `kGrBytes` ("match ggml"); IQ2_XS 74 B to be confirmed from
  `third_party/llama.cpp/ggml/src/ggml-common.h` static_asserts in M1.
- Reference code, all in reach:
  - `third_party/llama.cpp/ggml/src/ggml-common.h` — `block_iq2_xxs/xs/s`,
    `block_iq1_m` structs; `ggml-quants.c` — `dequantize_row_iq2_xxs/_xs/_s`,
    IQ1_M dequant, the grids (`kgrid_2bit_*`, `ksigns_iq2xs`, …).
  - `engine/src/p100_iq_gemm.cuh` — working P100 device kernels for TY 16/22/29
    (IQ2_XXS/IQ2_S/IQ1_M) incl. their shared-memory table handling.
  - `strata-v0.2.9/src/dsv41/ds4_iq*.{cuh,cu,cpp}` — all-IQ device kernels and
    a CPU reference (`ds4_iq_cpu.cpp`) covering IQ2_XS too.
- q4e touch points: `src/gguf_min.hpp:13` (GType enum), `src/gguf_min.cpp:17`
  (`gtype_info`), `src/q4e_kern.cuh:14` (T_ enum), `src/q4e_iq.cuh:116+`
  (`IQQ`/`iq_qload`/`iq_qdot`), `src/q4e.cu:793-806` (expert gate/up + down
  dispatch), `src/q4e.cu:1101-1140` (expert repack/layout), `src/q4e.cu:400-406`
  (`table_row` — already has IQ4_NL and Q8_0).
- Branch state: `add_nix_support` @ `80d2d60`, tree clean except the user's
  untracked `nix/Possible8xPCIefixes.md` (leave alone).

## Milestones

### M0 — Ground truth + the table decision  *(safe beside the engine)* — done 2026-12-15

Work:
1. Re-verify shard 1 SHA-256. — **done**: matches (`4177fa74…d73c6`).
2. BF16 table download + SHA verify. — **done**: `7acac59c…f70ad49` OK
   (40,960,917,696 B; the script's BF16-as-shard-2 symlink served the
   llama.cpp/strata route and was replaced for q4e in step 4).
3. Table-identity check (`nix/q4e_test/table_identity.py`): dequantize N random
   rows (fixed seed) from ISTA's BF16 table and from the Unsloth IQ4_NL table,
   compare. Pass = IQ4_NL quantization noise only: Pearson r > 0.99 and median
   relative error < 0.10. — **done, passed**: 65,529 seeded rows of q4e's
   128-element PLE rows; r = 0.997103, median rel err 0.0913, nRMSE 0.0761,
   worst row r 0.9951. Output: `nix/q4e_test/table_identity_out.txt`.
   (The script encodes GGUF's offset rule — absolute = align_up(header,
   general.alignment|32) + stored offset, as in gguf_min.cpp.)
4. Decision: **shard 2 = symlink to the Unsloth IQ4_NL file** — switched
   2026-12-15: `gsq-rco/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00002-of-00002.gguf` →
   `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf`, parsed back through the
   symlink (PLE, IQ4_NL, [128, 160003584]). No Q8_0 download. The BF16 file
   stays on disk for the strata fallback until M5 passes.

Verify: `sha256sum` outputs recorded; the identity script + its output log
committed under `nix/q4e_test/`.

Commit: `2157fe1` — q4e IQ3_S: M0 — PLE table identity: same weights, shard 2 = Unsloth IQ4_NL

### M1 — The reader accepts all 912 tensors  *(host-only, no engine impact)* — done 2026-12-15

Work:
- `gguf_min.hpp`: add `G_IQ2_XXS = 16, G_IQ2_XS = 17, G_IQ2_S = 22, G_IQ1_M = 29`.
- `gguf_min.cpp` `gtype_info`: `{256,66}`, `{256,74}`, `{256,82}`, `{256,56}`
  (IQ2_XS's 74 confirmed against `ggml-common.h` first).
- New host test `nix/q4e_test/iq3s_gguf_test.cpp`: constructs `GgufMin` over
  ISTA's shard 1 (the constructor calls `gtype_info` on every tensor, so a
  throw = a missing type), then asserts: 911 tensors load, the 13 tensors above
  are found with the right types, and (once shard 2 exists) `per_layer_token_embd.weight`
  is found with dims [128, 160003584]. A read-only tensor accessor may be added
  to `GgufMin` for the test.

Verify (rerunnable, no GPU, no build system):
```
g++ -std=c++17 -I engine-q4e/src nix/q4e_test/iq3s_gguf_test.cpp \
    engine-q4e/src/gguf_min.cpp -o /tmp/iq3s_gguf_test
/tmp/iq3s_gguf_test /home/5dd578ff/shared/models/gsq-rco/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf
```
Expected: `OK: 911 tensors; IQ1_M=2 IQ2_XXS=4 IQ2_XS=2 IQ2_S=5; PLE <found|absent>`

Commit: `q4e: the GGUF reader knows IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S (ISTA's IQ3_S), host test`

Outcome (a7e06bc): 912 tensors (911 + PLE), the 13 expert tensors with the
right types and dims, census IQ1_M=2 IQ2_XXS=4 IQ2_XS=2 IQ2_S=5, PLE
[128,160003584] IQ4_NL row_bytes=72 11.52 GB, blk.40.* = 30 tensors —
`OK: 912 tensors; IQ1_M=2 IQ2_XXS=4 IQ2_XS=2 IQ2_S=5; PLE found`.

### M2 — Device dequant kernels for the 4 types  *(code + light checks; GPU proof in M4/M5)* — done 2026-12-15

Work:
- `q4e_kern.cuh`: add `T_IQ2_XXS = 16, T_IQ2_XS = 17, T_IQ2_S = 22, T_IQ1_M = 29`.
- `q4e_iq.cuh`: `IQQ<>` specializations + `iq_qload`/`iq_qdot` branches for the
  four types. Decode logic ported from `p100_iq_gemm.cuh` (16/22/29) and
  `ggml-quants.c` `dequantize_row_iq2_xs` (17); grid/sign tables following the
  existing `g_iq3s_grid` pattern (IQ2_XXS grid 384 entries, IQ2_S 16 KB,
  IQ1_M 64 KB per the strata comments).
- `q4e.cu`: expert gate/up + down dispatch cases (~793-806); extend the
  repack/layout path (~1101-1140) so the four types are read in whatever layout
  the expert kernels expect — following the IQ3_S precedent (repack vs native
  decided by reading that code, evidence in the commit).

Verify:
- Host math cross-check: the decode transcribed to host code vs ggml's CPU
  reference (`ggml-quants.c` or `ds4_iq_cpu.cpp`) on random blocks — must match
  bit-for-bit. Catches layout/logic errors before any GPU work.
- Compile check: one sequential `nvcc -arch=sm_60 -c` of a minimal TU that
  instantiates the new kernels (single job, ~1 core — not a 12-core build;
  vetoable).
- Full numerical GPU check + output quality: deferred to the M4/M5 window.

Commit: `q4e: device dequant for IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S, expert dispatch (ISTA IQ3_S)`

Outcome (5fb916f): all four types decoded end to end — win path, first-
version dot, fast path, pf path, dispatch, repack (`q4e_repack.hpp`:
IQ2_XXS 72 B, IQ2_XS 80 B, IQ2_S 88 B, IQ1_M 64 B card strides).
`nix/q4e_test/iq2_bitmatch.cpp`: grids byte-identical to ggml's tables,
sign trick exhaustive (all 256 sign bytes × 36 magnitudes), 10
superblocks per type (zero, all-ones, 8 f16-edge d's with random bodies)
bit-identical vs ggml's `dequantize_row_*` — `OK: 4 types, 10
superblocks each, bit-identical`. Found + fixed on the way: `g_iq1s`
declared [2048] holding 16384 int8; IQ2_S quarter stride 16q → 8q;
IQ2_XS quarter word selection → `(l < 2 ? wa : wb)`; iq_dec's IQ3_S
catch-all `else` → `else if constexpr`. Compile check: full
`nvcc -O0 -arch=sm_60 -c q4e.cu` (the build's one CUDA TU, every new
kernel path instantiated): 0 errors, the two -Wterminate warnings
pre-existing in the profiler.

### M3 — Shard 2 (PLE table) wiring + launch profile  *(safe)* — done 2026-12-15

Work:
- Shard-2 symlink: **already in place from M0** —
  `Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00002-of-00002.gguf` → Unsloth's IQ4_NL table
  (the M1 test confirms `GgufMin` picks it up beside shard 1; the name must
  match `-0000N-of-0000M` exactly). Remaining: confirm `row_bytes` = 72 and
  the PLE census in the M1 test output.
- `iq3s_profile.json`: copy of the live profile with `--native` → ISTA shard 1
  (and the vision block's model path updated). Live `profile.json` untouched.

Verify: M1's test rerun now reports the PLE table found across both shards,
with type, dims and `row_bytes`; profile `diff` shows only intended changes.

Commit: `q4e IQ3_S: M3 — shard-2 PLE wiring + launch profile`

Outcome (e382bcb): M1's test rerun over shard 1 + the M0 symlink reports
PLE [128,160003584] type=20 (IQ4_NL) **row_bytes=72**, 11.52 GB, census
as in M1 — `OK: 912 tensors; ...; PLE found`. `profile/iq3s_profile.json`
committed: a copy of the live profile with exactly two lines changed
(`vision.model` + `--native` → `gsq-rco/…IQ3_S-00001-of-00002.gguf`);
the live `profile.json` is untouched (it is the rollback config).
model_name kept for client continuity. **For M5**: the profile's `exe`
is the old store path — after M4's `nix build .#q4e` it must point at the
new build's `bin/q4e`.

### M4 — Full build  *(user-windowed)*

Work: `nix build .#q4e`. Two options, user picks:
(a) beside the running engine with strictly limited parallelism — against the
    no-heavy-build rule, needs explicit OK;
(b) inside the M5 window after the engine is stopped (default).

Verify: build succeeds; `nix flake check` passes; protocol tests (16/16,
`nix/q4e_test`) if they run without the full model.

Commit: any fixes M4 forces, with the build evidence in the message.

### M5 — Live swap + end-to-end  *(user-orchestrated window; brief session interruption)*

Work: stop q4e → launch with `iq3s_profile.json` → observe. Rollback ready:
old profile + the exact saved command line restart the current engine in
seconds.

Verify checklist (all recorded in the commit message):
1. Load log: no type errors; `token and PLE tables in own memory (~11.8 GB)`.
2. VRAM within 2×16 GiB; RSS ≲ 35 GiB.
3. `/v1/models` + a chat completion → coherent text.
4. tok/s vs today's ~112 baseline.
5. Optional: fixed-prompt quality comparison against the old engine's answers.
6. Vision: mmproj-F16 kept; if `--vision` misbehaves, run text-only first,
   then re-enable.

Commit: `q4e IQ3_S: M5 — live verification (load, generation, tok/s)`

### M6 — Wrap-up

Work: HISTORY-style entry; plan doc status updates; decide whether the 38 GiB
BF16 table stays (strata-split-2 fallback) or goes (279 GiB free either way).

Commit: `docs: IQ3_S on q4e — outcome`

## Risk register

| Risk | Mitigation |
|---|---|
| IQ2_XS layout subtleties (bq2m grids) | ggml source in-tree + strata CPU reference + M2 host bit-match before any GPU work |
| Expert-kernel layout assumptions (repack) | follow the IQ3_S path; compile + host-math checks; M5 is the proof |
| Tables differ (identity check fails) | Q8_0 fallback: 20.3 GiB download, `q8_0_row` already exists |
| Build OOM beside the engine | M4 windowed by default (option b) |
| M5 interrupts this session | user times it; rollback command recorded in M3's commit |