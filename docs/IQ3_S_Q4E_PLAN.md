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
  (Scope superseded by the M2c census below: also 16 IQ3_XXS expert tensors,
  10 IQ4_XS dense attention tensors and a BF16 `token_embd.weight` — the
  three M2b gaps. The list above is what M1/M2 were built against.)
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

### M2b — Close the three type gaps  *(worktree of add_nix_support; safe beside the engine)* — done 2026-12-15

The M5 dry run (15 Dec) crashed at load: `q4e serve: deq_k_row: type 23`, seconds
after start, before any GPU allocation (nvtop showed the process, no VRAM). The
M2c census below shows **three** gaps, not one:

- **A — IQ4_XS (23) as dense weights** (10 attention tensors:
  `blk.{0,1,30,32,34,37}.attn_qkv_gate`, `blk.3.attn_q`, `blk.27.attn_output`,
  `blk.0.ssm_out`). Path traced: `any_to_q8(23)` → `row_f32` → `deq_k_row` →
  throw (`q4e.cu:272`; the nameless message matches the crash). Fix: a
  `T_IQ4_XS` branch in `deq_k_row` — host port of ggml's
  `dequantize_row_iq4_xs` (`ggml-quants.c:2743`; block 136 B = d + scales_h +
  `scales_l[4]` + `qs[128]`, `ls = ((scales_l[ib/2] >> 4*(ib%2)) & 0xf) |
  (((scales_h >> 2*ib) & 3) << 4)`, `dl = d*(ls-32)`, values through
  `kvalues_iq4nl`, already in the engine for IQ4_NL). Routing needs no change:
  both `any_to_q8` and `row_f32` already fall through to `deq_k_row`.
- **B — IQ3_XXS (18) as experts** (16 tensors: `blk.{8,9,11,12,13,18,37}.ffn_
  {gate,up}_exps`, `blk.{15,35}.ffn_down_exps`). No `T_IQ3_XXS` in the engine
  at all — `iqxt` (`q4e_kern.cuh:25`) omits 18, `dispatch_exp` would throw
  `q4e.cu:808`. Fix: full 7th-IQ-type support — enum + `iqxt`,
  `g_iq3xxs_grid[256]` (uint32, `ggml-common.h:1017`; added to
  `gen_iq2_tables.py`; `ksigns_iq2xs` already generated), branches in
  `iq_qload`/`iq_qdot`/`iq_blk32`/`dotq2`/`kq_load`/`kq_dot`/`iq_load`/
  `iq_dec`/`dispatch_exp`+`dn`, repack layout in `q4e_repack.hpp` (98 B blocks
  = d + `qs[96]`, card stride to follow the kernel load widths as in M2, 8- or
  16-aligned), decode per `ggml-quants.c:2575`: per 32-block, `aux32` = u32 at
  `qs+64+4*ib32`, `db = d*(0.5f + (aux32>>28))*0.5f`, signs
  `ksigns_iq2xs[(aux32 >> 7*l) & 127]`, values `db * iq3xxs_grid[qs[2l(+1)]]`.
  Reference device kernel: `engine/src/p100_iq_gemm.cuh` TY==18 (the source M2
  used for 16/22/29). Geometry from the census: gate/up rows 784 B = 8×98,
  down rows 196 B = 2×98.
- **C — BF16 table rows** (found by the M2c audit, not by the crash): ISTA
  keeps `token_embd.weight` in BF16 ([2048, 248320], 1.02 GB — full precision,
  a deliberate RCO choice). The engine's table paths assume quantized tables:
  `table_row` (`q4e.cu:400-406`) falls through to `deq_k_row` → throw on the
  first token (`emb_row`, `q4e.cu:4161-4172`; the PLE lookup at `q4e.cu:4156`
  shares `table_row`), and `fold_emb`/`k_fold_emb`
  (`q4e.cu:1686-1690`, `q4e_win.cuh:4779`) is a binary Q6_K-or-IQ4_NL
  assumption — BF16 would decode as IQ4_NL, silent garbage, were the fold to
  run. Fix: BF16 branch in `table_row` and in `k_fold_emb` (or exclude BF16
  from the fold and from the graph registration, `q4e.cu:1759`). The PLE table
  stays IQ4_NL (M0; user decision in M2c), so its path is unaffected.
- **D — run-script fail-fast**: `run_iq3s_Qwen4_35b.sh`'s health-wait loop
  checks the server pid each second and dies immediately with the log tail
  pointer when it is gone (the dry run burned ~10 min waiting on a dead
  server).

Also in scope: extend the bit-match harness to **IQ3_S (21)** — the dominant
expert type (91 tensors) has no recorded q4e bit-match (it predates the M2
harness; ported from `p100_iq_gemm.cuh`). Same harness, same edge blocks —
cheap insurance that GSQ's dominant quantization is bit-exact.

Verify: `iq2_bitmatch.cpp` extended — IQ3_XXS + IQ4_XS (+ IQ3_S) vs ggml's
`dequantize_row_*`, bit-identical, 10 superblocks each; `iq3s_gguf_test.cpp`
expectations extended (IQ3_XXS=16, IQ4_XS=10); `nvcc -O0 -arch=sm_60 -c
q4e.cu` 0 errors. One commit.

Outcome (done 2026-12-15, one commit on add_nix_support):

- **A — IQ4_XS dense**: `deq_k_row` gained the `T_IQ4_XS` branch (host port of
  `dequantize_row_iq4_xs`, the same roundings: `ls = ((scales_l[ib/2] >>
  4*(ib%2)) & 0xf) | (((scales_h >> 2*ib) & 3) << 4)`, `dl = d*(ls-32)`,
  `kvalues_iq4nl`). Two routing fixes the trace above did not show: `ssm_out`
  and `attn_output` go through `mat()`, not `any_to_q8`, so `mat`'s
  dense→Q8_0 condition gained `G_IQ4_XS` (else raw upload, "no kernel for
  type 23" at `mv()`); and M2's `repack_iq` catch-all would have thrown on
  type 23 at the load of UD-Q3_K_XL's IQ4_XS *experts* (the 12 Dec code
  uploaded them as-is) — `repack_iq` now returns type 23 unchanged (the file
  layout is the card layout).
- **B — IQ3_XXS experts**: full 7th-IQ-type support. `T_IQ3_XXS = 18` in the
  enum + `iqxt`; card stride **112 B** — `qs[64] | aux[32] | d | pad 14`,
  16-aligned, uint4 loads, the IQ3_S precedent (the file's 98 B = d +
  `qs[96]`, `qs[64..95]` the 8 aux32 words); `repack_iq3_xxs` + dispatcher
  case 18; branches in `iq_qload`/`iq_qdot`(+SG)/`iq_blk32`/`dotq2`/`kq_load`/
  `kq_dot`/`iq_load`/`iq_dec`/`dispatch_exp` (`dispatch_dn` routes via
  `iqxt`, so blk.15/35's down experts come along); `KSB`/`KQ` specializations;
  the G3 shared-grid optimization extended (256 entries, 1 KB a block);
  `g_iq3xxs_grid[256]` generated. Census re-verified with `iq3s_tsv`: 16
  tensors = 14 gate/up (blocks 8, 9, 11, 12, 13, 18, 37) + 2 down (15, 35).
- **C — BF16 table rows**: `bf16_row` (bits shifted into an f32, exact —
  `row_f32`'s BF16 branch refactored onto it) + the `table_row` branch, so
  `emb_row` serves ISTA's BF16 `token_embd` (and any BF16 PLE, though the
  user decision keeps Unsloth's IQ4_NL). The fold keeps its fast path:
  `k_fold_emb` gained the `BF` template branch (`bf2f`, q4e_kern.cuh),
  `fold_emb` dispatches on `G_BF16`, and the page-lock registration accepts
  BF16 — no exclusion, no silent-garbage path.
- **D — run-script fail-fast**: the health-wait loop checks the server pid
  every second (`kill -0` + the zombie state via `/proc/$PID/stat` — `run.sh`
  `exec`s server.py, so the pidfile pid is the server itself) and dies with
  the log's tail when it is gone, instead of waiting out 900 s. Tested:
  exited-unreaped / live / reaped / nonexistent all classify correctly.
- **IQ3_S bit-match (the in-scope extra)**: `repack_iq3s` moved from q4e.cu
  to `q4e_repack.hpp` and `g_iq3s_grid` from q4e_iq.cuh to the generated
  `q4e_iq2.cuh` (value-identical to the old hand table, verified entry by
  entry) so the test runs the real repack and checks the real grid; the
  harness now carries verbatim `dequantize_row_iq3_xxs` / `_iq3_s` /
  `_iq4_xs` and the card decoders for all three. One finding from the
  exhaustive `iq3_signed` check: the trick is exact only within the int8
  range (±mag representable, no carry), so the check covers mags 1..127 and
  asserts both grids' bytes stay inside 1..127 (they are 1..15 and 4..62).

Evidence (all rerun for this commit):

- `iq2_bitmatch`: **OK: 7 types, 10 superblocks each, bit-identical**
  (IQ2_XXS / IQ2_XS / IQ3_XXS / IQ3_S / IQ2_S / IQ4_XS / IQ1_M; grids
  byte-identical to ggml's, repack layouts + pad bytes checked, card decodes
  vs ggml's dequantizers memcmp-equal on zero / all-ones / f16-edge / random
  superblocks).
- `iq3s_gguf_test`: **OK: 912 tensors; IQ1_M=2 IQ2_XXS=4 IQ2_XS=2 IQ2_S=5
  IQ3_XXS=16 IQ4_XS=10; PLE found** (want-list extended to 19 tensors over
  the six types).
- `nvcc -O0 -std=c++17 -arch=sm_60 -c q4e.cu`: **0 errors** (4 m 10 s; the
  only warnings are the pre-existing `-Wterminate` ones in
  `q4e_pf_read.cuh`, untouched here).

M5's first window attempt (15 Dec, ~16:00) then exposed one more site, and
the audit closed it:

- The engine **loaded ISTA's IQ3_S clean** (ready in 65 s, context 786432 —
  gap A's fix held: no `deq_k_row: type 23`), but the **first request** threw
  `q4e-pf: experts of type 18` — `kq_dispatch` (`q4e_pf_read.cuh:62`), the
  prefetch reader's own expert dispatch, feeds `MoeGU`/`MoeDown` and had M2's
  four ISTA types but not 18. The chat template pushes the prompt past
  `pf_min`, the reader took the prefill's experts, and the request died with
  0 tokens (`finish_reason=None`). The M2c coverage matrix traced load paths
  and tensor-type paths but missed this runtime dispatch — the lesson: every
  `switch` on a type is a dispatch site, load or not.
- Fix: `case T_IQ3_XXS` in `kq_dispatch`. The downstream was already ready —
  `MoeGU`/`MoeDown` route through `kq_load`/`kq_dec`, which dispatch on
  `iqxt` into the `iq_load`/`iq_dec` branches M2b added (and the 112-byte
  card stride keeps every pf load 16-aligned).
- Exhaustive sweep after the fix: every type-throwing site in the engine
  (`gtype_info`, `f32_of`, `deq_k_row`, `dispatch`, `dispatch_exp`,
  `kq_dispatch`, `repack_iq`) and every `switch` on a type checked — `kq_
  dispatch` was the last gap. Census re-checked for the next-likely sites:
  `output.weight` Q6_K (dispatch ✓), MTP `blk.40` experts Q4_K (✓), the
  diverse `attn_output` types (Q5_K/Q8_0/Q6_K/IQ4_XS/Q4_K — all through
  `mat()` ✓).
- Evidence: `nvcc -O0 -arch=sm_60 -c q4e.cu` **0 errors** again (4 m 18 s).
  The user's rollback (80d2d60, old engine) serves again in the same window:
  "George Washington" ✓.

### M2c — GSQ/RCO shape audit: the GGUF vs the code  *(read-only, safe beside the engine)* — done 2026-12-15

Requirement (user, 15 Dec): shapes follow ISTA's IQ3_S as closely as possible —
GSQ (Gumbel-Softmax quantization) + RCO (Riemannian-constrained bit allocation)
is why this quant beats Unsloth's Q4_K on perplexity; the per-tensor type map
**is** the design, so the engine must consume it bit-exactly and never
renormalize. Review: every tensor's GGUF name/dims/type/row_bytes vs the
engine's load paths, geometry and decode assumptions.

Method: `nix/q4e_test/iq3s_tsv.cpp` (census via `gguf_min`: name, type, dims,
row_bytes, nbytes per tensor, every shard beside the given one) over ISTA's
shards and Unsloth's Q4_K_XL shards; `nix/q4e_test/iq3s_shape_diff.py`
compares. Both committed with this section; outputs below.

Findings:

1. **Shapes are 100% identical.** 912 tensors on both sides, same name set,
   **0 dim mismatches** (row_bytes differ on 264 = the re-typed tensors minus
   `blk.1.ple_conv1d` BF16→F16, same row size). RCO re-typed **265 of 912**
   tensors and changed no shape: the engine's geometry — proven by the running
   Q4_K_XL engine on these very dims — transfers as-is. The only delta is type
   coverage. ISTA's design is "same model, re-allocated bits", so shapes need
   no adaptation at all; the engine's job is type-exact decode.
2. **The RCO map** (ISTA type × count): F32×335 (norms, gates, ssm state),
   Q8_0×286 (shared experts, hyperconnections), Q4_K×29, Q5_K×39, Q6_K×14
   (dense attention + MTP `blk.40`), IQ3_S×91 (most experts), IQ3_XXS×16,
   IQ2_XXS×4, IQ2_XS×2, IQ2_S×5, IQ1_M×2 (the rest), IQ4_XS×10 (attention:
   qkv_gate×6, attn_q×2, attn_output, ssm_out), BF16×78 (indexer, ple
   projections, attn_k/v in 10 layers, token_embd), IQ4_NL×1 (PLE via the M0
   symlink; ISTA ships it BF16). Vs Unsloth, the 265 re-types include
   (IQ3_S←Q4_K/Q5_K/Q6_K)×91, (BF16←Q8_0)×52, (IQ4_XS←Q8_0)×10,
   (IQ3_XXS←Q4_K/Q5_K/Q6_K)×16, (BF16←IQ4_NL)×1 (token_embd), (BF16←F16)×1.
   Low-bit experts sit in blocks {0,1,2,3,4,8,9,11,12,13,15,18,22,35,37} —
   RCO's per-block, per-tensor sensitivity allocation (`iq3s_shape_diff.py`
   prints the full map).
3. **ISTA keeps embeddings at full precision** — a design choice to honor, not
   a defect: `token_embd.weight` BF16 (1.02 GB; Unsloth: IQ4_NL), the PLE
   table BF16 (40.96 GB, shard 2, "ships separately, by design"),
   `blk.1.ple_conv1d` BF16 (Unsloth: F16).
4. **Gaps found → M2b**: IQ4_XS dense ×10 (the M5 crash), IQ3_XXS experts ×16
   (the next crash), BF16 table rows (first-token throw — and `fold_emb`'s
   binary Q6_K-or-IQ4_NL assumption is exactly the kind of hidden family
   assumption this audit exists to catch). No other gaps: every ISTA type has
   a path after M2b — dense BF16 via `mat`→`any_to_q8`→`row_f32`
   (`q4e.cu:311`, `dense_as_q8` excludes verified), indexer BF16 via the
   explicit branch (`q4e.cu:1026`), ple_key/value BF16 skipped from the F32
   copies on purpose (`q4e.cu:1047-1050`), ple_conv1d via `f32_of` (has a
   BF16 branch).
5. **The one data deviation — PLE table, user decision 2026-12-15**: ISTA
   ships the 20.5B-param PLE ("n-gram") table in BF16 (40.96 GB); q4e runs
   Unsloth's IQ4_NL version (11.52 GB, the M0 symlink, r = 0.997103 vs the
   BF16 original, M0). Keeping IQ4_NL is deliberate: the BF16 table will not
   fit resident beside the weights, and the room is needed for more context
   and sub-agents later. Everything else is ISTA's file, consumed as-is.
6. **Coverage matrix** (ISTA type → engine path → bit-match): dense F32/BF16/
   Q8_0/Q4_K/Q5_K/Q6_K ✓ (`mat`/`any_to_q8`/`row_f32`/`f32_of`); IQ4_XS ✗→
   M2b-A. Experts IQ2_XXS/IQ2_XS/IQ2_S/IQ1_M ✓ bit-identical (M2); IQ3_S in
   the engine, no recorded bit-match → M2b extends; IQ3_XXS ✗→M2b-B. Tables
   IQ4_NL ✓ (`iq4nl_row` + `k_fold_emb`); Q5_0/Q5_1/Q6_K ✓; BF16 ✗→M2b-C.
   Design-fidelity rule going forward: every decoder dispatches on the
   tensor's own type from the file (`any_to_q8`/`repack_iq`/`table_row` all
   do) — nothing may assume a family's type or renormalize values.

Commit: this section + M2b + `iq3s_tsv.cpp`/`iq3s_shape_diff.py`.

### M4 — Full build  *(user-windowed)*

Work: `nix build .#q4e`. Two options, user picks:
(a) beside the running engine with strictly limited parallelism — against the
    no-heavy-build rule, needs explicit OK;
(b) inside the M5 window after the engine is stopped (default).

Verify: build succeeds; `nix flake check` passes; protocol tests (16/16,
`nix/q4e_test`) if they run without the full model.

Commit: any fixes M4 forces, with the build evidence in the message.

### M5 — Live swap + end-to-end  *(user-orchestrated window; brief session interruption)* — done 2026-12-15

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

Outcome (done 2026-12-15, main tree at 83123b9; M2b-e's kq_dispatch fix was
the last blocker — the first window attempt had loaded clean but died on the
first request, `q4e-pf: experts of type 18`):

1. **Load log: clean.** `q4e serve: loaded in 59.1 s, spec 2, lookup 15, max
   context 786432`; `token and PLE tables in own memory (12.5 GB) in 2.2 s`
   (the BF16 token_embd is 1.02 GB over the old engine's IQ4_NL 0.29 GB);
   `q4e serve: 91 MB free on the cards when serving`. No type errors anywhere.
2. **VRAM within 2×16 GiB** ✓ (both cards 16183/16384 MiB). **RSS 50.2 GiB**
   — over the checklist's ≲35 GiB estimate (the host K/V for 786432 positions,
   the 207K-token prompt buffers, the 12.5 GB own tables), inside the 62 GiB
   machine with room; recorded as the measured value.
3. **Coherent text** ✓ — SMOKE TEST PASSED, finish_reason 'stop':
   "The first President of the United States was **George Washington**."
4. **tok/s vs the ~112 baseline**: 149.5 tok/s on the 33-token smoke prompt;
   109.9–122.6 tok/s on the 200K+ context requests; prefill 1564.4 tok/s.
5. **Beyond the checklist**: a 207,034-token prompt ran end to end (132 s
   prefill, 300 tokens, stop), and the context cache demonstrably works —
   the follow-ups reused 207,334–219,194 tokens (0.6–2.4 s reads instead of
   ~130 s) as the conversation grew past 219K. MTP drafts accepted 54–74 %.
   Every request finished 'stop' (108.6–149.5 tok/s generation throughout);
   zero errors/warnings in either log. The optional quality comparison against
   the old engine's answers was not run (the smoke answer is coherent);
   vision stayed on ("images on", encoder loaded).

### Layout change + download script (2026-12-18) — done

Work: the IQ3_S files move to the regular q4k directory, `/home/5dd578ff/
shared/models/`, where `get_qwen4_35b.sh` already puts the UD-Q4_K_XL files
(the goal line above says `gsq-rco/`; that was the 15 Dec layout). Shard 1
sits at the directory root, shard 2 a relative symlink to the IQ4_NL PLE table
beside it. `profile/iq3s_profile.json` follows (`--native` and `vision.model`
at the root). The live service's config (`/home/5dd578ff/shared/IQ3_S/
iq3s_profile.json`) is outside the repo and untouched.

The download follows the repo's pattern: `nix/q4e_test/get_qwen4_35b_iq3_GSQ.sh`
is a thin quick-start wrapper that `exec`s `setup.sh --model qwen4_35b
--quant gsq_rco`, as `get_qwen4_35b.sh` does for the q4k files; it just runs.
`setup.sh` gains the `gsq_rco` quant under `--model qwen4_35b`, pinned like
every target here (no Hub query, the convention the original setup.sh uses):
ISTA's shard 1 (revision `38e9fe26...`, the ground truth verified twice above)
and the PLE table in NEEDED, the shard-2 symlink after the download loop (the
abliterated/q3_k_xl hard link is the same idea). `fill_profile.py` gains the
`gsq_rco` quant (the IQ3_S shard names; `model_name` stays UD-Q4_K_XL's for
client continuity, as the committed profile does), so `setup.sh` writes the
IQ3_S run config too. The IQ3_S run comes from `get_qwen4_35b_iq3_GSQ.sh` on
its own (gsq_rco brings the PLE table shard 2 symlinks to, and setup.sh prepares
the tokenizer, strata and encoder); `get_qwen4_35b.sh` is the separate
UD-Q4_K_XL download. The 40.96 GB BF16 n-gram table is not downloaded: M0
verified the IQ4_NL table holds the same weights (r 0.997103).

Verify on this machine: `setup.sh --quant gsq_rco --check` reports the model
files in place (PLE and mmproj ok, the shard-2 symlink ok, shard 1 to verify on
first run) and, for a fresh run directory, the first-run todos (strata,
tokenizer, picture encoder, profile), exit 0; `fill_profile.py --quant gsq_rco`
writes the IQ3_S profile (shard names swapped, both shards found beside
`--native`); `run_iq3s_Qwen4_35b.sh`'s default-config path regenerates from the
updated template and exits "already serving" with the live service up on 8080
(untouched).

Commit: `setup.sh: the gsq_rco quant, ISTA's Qwen4 IQ3_S; get_qwen4_35b_iq3_GSQ.sh wraps it`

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
| BF16 token table (M2c find): `table_row` throws, `fold_emb` misdecodes | M2b-C: BF16 branches in `table_row`/`k_fold_emb` + bit-match |
| Build OOM beside the engine | M4 windowed by default (option b) |
| M5 interrupts this session | user times it; rollback command recorded in M3's commit |