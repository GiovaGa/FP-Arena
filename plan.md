# Plan: block floating point (BFP) storage in FP-Arena

Block exponent storage: a block of `B` consecutive array elements shares one exponent, and each element stores
only a signed integer significand. Like the v1 per-element `(E, M)` storage floats (see `git show
storage-float-plan:plan.md`), BFP is **storage only**: values are decoded to `float64` before any computation.

## 0. Current architecture (what BFP builds on)

- **Format + numpy reference**: `fp_arena/storage.py` — `StorageFormat(e, m, signed)` (L36-154), key regex
  `^e(\d+)m(\d+)(u?)$` (L28), `parse`/`is_key` (L130-143), integer-only `encode` (L157), `decode` (L189),
  `quantize` (L205).
- **C++ codec**: `fp_arena/runtime/include/fp_arena/storage_float.h` — `fp_arena::storage_float<E,M,Signed>`
  (uint struct), implicit encode ctors (L125-128), explicit-only conversions out (L131-138); IEEE bit helpers
  `detail::ieee_layout/ieee_to_bits/ieee_from_bits` (L50-84; memcpy-based, host/device, fast-math-exact).
- **Typeclass**: `fp_arena/dtypes.py` — `StorageFloat(typeclass)` (L129-187), `type` = numpy uint, `ctype` = the
  template. `setattr(dace, typename)` makes a Python tasklet's `dace.sfloat_e5m2(x)` lower to the C++ functional
  cast (DaCe `codegen/targets/cpp.py` L1815-1818; `dace.<T>(a, b)` lowers to `ctype(a, b)` too).
  `to_json`/`from_json`/`__reduce__`, cached factory `storage_float()` (L190-197); `register()` (L215-238) adds
  `"StorageFloat"` to `dace.serialize._DACE_SERIALIZE_TYPES`; `_teach_dace_storage()` (L291-323) patches
  `result_type_of` to the compute type and the Fill literal.
- **Environment / header attach**: `fp_arena/environments.py` `FPArenaStorage` (L51-72);
  `fp_arena/extensions.py` substring markers (L37-44) attach the header on `"fp_arena::storage_float"`. Storage
  floats are not in `PRECISE_MATH_ENVIRONMENTS`, so fast-math stays on.
- **Retyping pass**: `fp_arena/transformations/change_and_propagate_fp_types.py`
  - `_is_fp` (L55); `_promote` StorageFloat rule (L80-86); union-find classes across NestedSDFG boundaries and
    views (L129-234); `_states_in_order` visits `ConditionalBlock` branches (L112-122).
  - `storage_only` skips inference and applies pins only (L1511-1512), then:
    `_check_storage_only` (L540-571) rejects library nodes, pointer (bulk) tasklets, WCR, NestedSDFG symbol
    mappings touching retyped data; `_cast_control_flow_reads` (L610-638) wraps interstate/branch reads;
    `_homogenize_tasklet_dtypes` (L688-731) isolates every conversion in a scalar cast tasklet
    `_out = dace.<T>(_in)` via `_cast_tasklet` (L459-487), `_cast_before` (L641), `_cast_after` (L663);
    `_insert_edge_casts` (L739-877) handles map-boundary and AccessNode→AccessNode copies (`cast_copy_map_*`).
  - `preserve_interface` turns a pinned argument into a transient `fp_casted_<name>_<T>` (L1581-1645): a
    `copy_in` state (fusion barrier) fills it with an elementwise `cast_map_<orig>_to_<casted>`
    (`_add_copy_map`, L881-962) — a **whole-array write** — and `copy_out` copies written arrays back.
  - So every encode and decode is already an isolated, recognisable cast tasklet. BFP lowering hooks there.
- **Search / experiment layer**:
  - `fp_arena/search/registry.py` resolves `e<E>m<M>[u]` keys (L26-61).
  - `fp_arena/search/retarget.py`: `apply_precision` (L127-153) calls the pass with `storage_only`;
    `apply_target` (L240-271) does GPU offload → `VectorizeGPU` if `HAS_VECTORIZATION` (L17-24) → block size.
  - `fp_arena/search/runner.py` L270-288: `build_candidate_sdfg` = precision → target → compile.
  - `fp_arena/search/timers.py` L29-44: states with a `cast_map_*` map count as `cast_in`/`cast_out`.
  - `fp_arena/search/knobs.py`: `_bits` (L116-122) orders ladder rungs; storage keys are excluded from the
    constants knob (L210). `search.py` L602 still uses `_BITS.get(..., 64)`, so storage keys score 0 bits
    saved — an existing gap.
  - `examples/experiment_storage_formats.py`: pins every float input in `experiment.inputs` (L255-257) with
    `storage_only=True`; per-point failures recorded as `failed:` rows (L108-111, L151-153); `_format_arg`
    (L77-85) accepts any `e<E>m<M>`; one `run_error` per point (L140-154).
- **Access patterns that matter**: heat3d — `A`, `B` read+written every step, only the interior `[1:-1]`
  written; vadv — `utens_stage` read+written; hdiff — read-only inputs; CloudSC — `[klev, klon]` arrays with
  `klon` contiguous, one GPU thread per column (`offload_cloudsc_to_gpu.py`), `gpu_vectorize=False`; most pinned
  inputs read-only (`plude` probably INOUT — verify).
- **DaCe GPU codegen** (`dace/codegen/targets/cuda.py` L3829-3884): last map param → `threadIdx.x`; a bounds
  guard `param < max+1` is emitted when the range is not a multiple of the block size. `int_floor`/`int_ceil`
  exist for host and device (`dace/runtime/include/dace/math.h` L110-129). `add_memlet_path` creates scope
  connectors automatically (`dace/sdfg/state.py` L2782ff). Vectorization config:
  `dace/transformation/passes/vectorization/config.py`.

## 1. Format design

**Key** `b<B>e<E>m<M>`, e.g. `b32e8m7` → type name `bfp_b32e8m7`, C++ `fp_arena::block_float<32, 8, 7>`.

- `B`: block length, power of two, 2..64 (default 32: warp size, MX block size).
- `E`: shared-exponent width, 1..10 (same bound as `StorageFormat`), bias `2^(E-1)-1`, stored as `uint8`
  (E ≤ 8) or `uint16`.
- `M`: per-element magnitude bits. Element = two's-complement integer of `M+1` bits (`int8` for M ≤ 7, `int16`
  ≤ 15, `int32` ≤ 31, `int64` ≤ 52). Explicit leading bit, no hidden bit.
- With E=8, `b32e8m7` is MXINT8 (E8M0 scale + INT8 elements, fixed point 1.6).
- Cost: `M+1 + E/B` bits per element (`b32e8m7` = 8.25).
- Note: `M` means something different than in `e<E>m<M>` (open question 1).

**Element value**: `q · 2^(ê − (M−1))`, `ê = f − bias`. Decode = int→float conversion × a power of two built
from bits (exact in double). Always decodes to double: `compute_typeclass = float64`.

**Shared exponent (on write)**: `amax` = integer max of `bits(x) & ~sign` over the block (positive-IEEE ordering
trick already in `storage_float.h` L104-106; fast-math-safe, vectorises). `ê = floor(log2 amax)` from the
exponent field, clamped to `[−bias, 2^E−1−bias]`. All-zero blocks and blocks with `amax` below the smallest
scale get `ê_min`; small values become small integers (gradual underflow for free). Double subnormals → `ê_min`.

**Element encode**: `q = RNE(x · 2^(M−1−ê))` on the integer mantissa (shift + round-half-even on dropped bits;
integer-only, bit-exact vs. numpy). Clamp to `±(2^M − 1)` (symmetric; `−2^M` unused). When the block max rounds
up to `2^M` it clamps (MX behaviour: error ≤ 1 ulp, deterministic, single pass). Alternative: bump the exponent
and re-round (open question 2).

**Specials (v1, consistent with StorageFloat)**: no inf/NaN; inf/NaN inputs count as `amax = max` and saturate
to `±(2^M−1)` at `ê_max`; −0 → +0. Option: reserve exponent field `2^E−1` as a NaN block, as E8M0 does (open
question 3).

**Block shape**: 1D along the stride-1 dimension (from `desc.strides`), aligned to index 0 of the whole array
(not of a subset). The last block may be partial; exponent count `int_ceil(N, B)`. 2D tiles rejected in v1:
GPU warps and the vectorizer both work along the contiguous dimension, and tiles complicate the exponent index.

**Exponent storage: separate array, not interleaved.** `<arr>_bexp` has the same shape except the contiguous
dimension, which is `int_ceil(N, B)`. The mantissa array keeps its exact shape and indexing, so memlets,
coalescing and the vectorizer are unchanged. On GPU a warp reading 32 consecutive elements loads one exponent
byte (L1 broadcast). Interleaving (33-byte struct per B=32 int8 block) breaks `A[j]` indexing (becomes
`blk[j/B].q[j%B]`) and alignment. Padding the mantissa array to a multiple of B is a later optimisation for
unmasked vector tails.

**C++ types**:
- `bfp_mantissa<B,E,M>`: holds the integer, **no conversions** — any unlowered access is a compile error (same
  safety idea as `storage_float`).
- `block_float<B,E,M>`: format traits + static `decode(q, f)`, `block_exponent(const F*, n)`,
  `encode_elem(x, f)`, `encode_block(const F*, n, q*, f*)`, `decode_block(...)`.
- Device-only `warp_block_exponent(x)`: `__shfl_xor_sync` max over log2(B) steps, or `__reduce_max_sync` for
  B=32.
- `bfp_element<B,E,M>(q, f)` with `explicit operator double/float`, so Python tasklets decode as
  `_out = dace.float64(dace.bfpe_b32e8m7(_in, _exp))`, reusing the existing `dace.<T>(...)` lowering.

## 2. Writes (the hard part)

A single-element store cannot be encoded alone: the block exponent depends on all B elements. After the
storage-only pass every write into a BFP container X is a cast tasklet `_out = dace.bfp_…(_in)` whose output
path leads to X. Each site is classified:

| Class | Pattern | Handling | Phase |
|---|---|---|---|
| **W0 whole-array write** | `copy_in` `cast_map_<orig>_to_fp_casted_…` from `_add_copy_map` | Replace with a block-encode map over `(…, jb)`: CPP tasklet with pointer input `orig[…, jb*B : min(N,(jb+1)*B)]` and outputs `X[…]`, `X_bexp[…, jb]`. Keep the `cast_map_` prefix so timers count it as `cast_in`. | 1 |
| **W1 block-tiled write (CPU)** | Map writes `X[…, j]`, `j` a map param over `[a:b]` with `a % B == 0`, end aligned or `= N`, unconditional, sole writer of X in the scope. Also the common CPU case where the contiguous loop is sequential within each parallel iteration (threads own whole rows). | Strip-mine `j` by B (aligned at 0); inner lanes write a local `X_blk[B]` (register, compute type); a block-encode tasklet writes the block + exponent. Parallel over blocks → no races. | 3 |
| **W2 warp-cooperative write (GPU)** | After offload: GPU map x param is the contiguous index with offset ≡ 0 mod B, `gpu_block_size[0] % 32 == 0`, B divides 32, unconditional write, no bounds guard (extent multiple of block size or lanes padded), no vectorization. | Cast tasklet becomes CUDA code: lane exponent → shuffle-max over B lanes → encode with shared `ê`; lane `% B == 0` writes the exponent. One warp owns each block → no races. Extension: widen the map range to block boundaries; out-of-range lanes reload and re-encode their old value (makes heat3d's interior `[1:N-1]` legal). | 3 |
| **W3 staging (general fallback)** | Any other non-WCR write: partial/unaligned subsets, data-dependent indices, conditional writes, nested-SDFG writes. | See below. | 2 |
| **W4 scalar read-modify-write** | Store in purely sequential code (no parallel scope over the contiguous dim). | Decode block, insert, re-encode; O(B) per store. Optional, low priority. | later |
| **Rejected** | WCR into X (already rejected, `_check_storage_only` L558); bulk/pointer tasklets and library nodes (already rejected); per-element encode in a parallel map without W1/W2 legality. | Error, or fallback policy. | |

**W3 staging**, per state S that writes X:
1. Add transient `X_stage` in the compute type (full shape, or bounding box of the writes).
2. Redirect each encode cast tasklet's output path and access node to `X_stage`; the cast becomes an fp64
   identity.
3. Read-after-write inside S: access nodes of X with in-edges, and their readers, are renamed to `X_stage` and
   their decode casts dropped. Reads of the old X earlier in S still decode from X.
4. Hull = union of propagated outer write subsets of X in S, widened to block boundaries (whole array if not
   analysable).
5. If the hull exceeds the written subset (partial block), add a decode map over the hull into `X_stage` in a
   state before S (read-modify-write).
6. Add a state after S with an encode map over the hull blocks (`X_stage` → `X`, `X_bexp`), labelled
   `bfp_encode_map_*` (not `cast_map_*`) so it counts as kernel time.
7. Merge consecutive writer states with no read of X in between.

Semantics: every block write re-quantizes the whole block. Unwritten lanes are re-rounded only if the shared
exponent grows (re-encoding with the same `ê` is idempotent). In time loops like heat3d boundary lanes can drift
over many steps (open question 5).

**GPU races**: per-element direct encode in a parallel kernel races — two warps write the same `X_bexp[jb]`,
lanes encode with inconsistent exponents. `atomicMax` on the exponent doesn't fix it (lanes that already encoded
used a stale exponent; would need a second kernel). Race-free options are only staging (elementwise fp64 writes,
then one thread/warp per block), W2 warp ownership, and W1 block-parallel maps. On CPU OpenMP, false sharing on
`X_bexp` cache lines is a performance concern only. Debug builds can assert `__activemask() == 0xffffffff` in
W2 tasklets.

**Reads** are always legal: decode cast + exponent memlet. For a cast tasklet with `_in` from X, add `_exp` with
the memlet derived from `_in` by replacing the contiguous index `x` with `x // B` (range `[a:b]` →
`[a//B : (b−1)//B + 1]`), routed with `add_memlet_path` from an `X_bexp` access node through the same map
entries. Propagation of `int_floor` may fall back to a conservative range — correct, and the exponent array is
tiny.

**Legality check** `block_float_legality(sdfg, name, fmt) -> ok | reason`, run before the pass. Rejects:
- arrays with no stride-1 dimension, scalars, single-element arrays;
- non-trivial views of X;
- X read in interstate/branch conditions or assignments (would need `X_bexp[i//B]` in interstate expressions;
  deferred);
- NestedSDFG boundaries where the passed contiguous range is neither full nor collapsed to size 1, nor provably
  starts at `≡ 0 mod B` (sympy check);
- `preserve_interface=False` (caller would have to pass the exponent array);
- Phase 1 only: any write other than W0;
- Phase 3: GPU vectorization.

Fallback policy `on_illegal = "raise" | "skip" | "storage_float:<key>"`; `skip` leaves the array unpinned and
records it.

## 3. Changes, file by file

1. **`fp_arena/storage.py`**: frozen `BlockFormat(b, e, m)` with `bias`, `mantissa_dtype`, `exponent_dtype`,
   `bits_per_element`, `key`, `name`, `ctype`, `parse`/`is_key` (regex `^b(\d+)e(\d+)m(\d+)$`).
   `block_encode(x, fmt, axis=-1) -> (q, f)`, `block_decode(q, f, fmt, axis, dtype)`, `block_quantize` —
   integer-only, vectorised, tail block padded internally. Optional `parse_storage_key(key) -> StorageFormat |
   BlockFormat`.
2. **`fp_arena/runtime/include/fp_arena/block_float.h`** (new): the types from §1. Move `detail::ieee_*` to
   `fp_arena/detail/ieee.h`, included by both headers. Everything `FP_ARENA_HD`; warp helpers under
   `__CUDACC__`. `static_assert`s on B, E, M.
3. **`fp_arena/dtypes.py`**: mixin `StorageOnly` with `compute_typeclass` (`StorageFloat` inherits it).
   `BlockFloat(typeclass, StorageOnly)`: `type` = numpy int, `ctype` = `fp_arena::bfp_mantissa<B,E,M>`,
   `compute_typeclass` = float64; `to_json` `{"type": "BlockFloat", b, e, m}` / `from_json`, `__reduce__`,
   cached factory `block_float(b, e, m)`, `element_typeclass` (`bfpe_*`, ctype `bfp_element<…>`) registered on
   `dace`. `__call__` raises `TypeError` with a hint (no per-element encode). `register()` adds `"BlockFloat"`
   to `_DACE_SERIALIZE_TYPES`. `_teach_dace_storage`: `as_compute` checks `StorageOnly`; Fill stays rejected.
4. **`fp_arena/environments.py`, `fp_arena/extensions.py`**: new `FPArenaBlockFloat` environment (frame + cuda
   headers); marker `("fp_arena::bfp", "fp_arena::block_float")` in `ENVIRONMENTS` (L37-41); not precise-math.
5. **`fp_arena/transformations/change_and_propagate_fp_types.py`**: `isinstance(…, StorageFloat)` →
   `StorageOnly` at L58, L83-86, L475, L1418, L1463. `_cast_tasklet` keeps a one-argument placeholder form for
   BFP (the lowering must replace it; leftovers are a C++ compile error). At the end of
   `change_and_propagate_fp_types`, after interface preservation (L1645): if any array at any level has a
   `BlockFloat` dtype, call `lower_block_floats(sdfg, on_illegal)`. Add `on_illegal` to the signature.
6. **`fp_arena/transformations/block_float.py`** (new, core):
   - `legality(...)`, `_contiguous_dim(desc)`.
   - `_add_exponent_arrays`: for every BFP descriptor at every level add `<name>_bexp` (uint; transient flag
     copied).
   - `_thread_nested_boundaries`: for each NestedSDFG edge carrying a BFP class member, add an inner
     `<conn>_bexp` connector + descriptor; shape/strides follow the outer subset on the contiguous dim (full →
     `int_ceil`; collapsed → same). Inner dims matched by stride.
   - `_lower_decodes`: every cast tasklet whose `_in` reads BFP data gets the `_exp` path and code
     `_out = dace.<orig>(dace.bfpe_…(_in, _exp))` — covers `_cast_before` sites, `_insert_edge_casts` read
     sites, `copy_out` `cast_map_*`, `cast_copy_map_*`.
   - `_lower_encodes`: classify W0/W1/W3 and rewrite.
   - Helpers `_add_block_encode_map(state, src, dst, dst_bexp, hull)`, `_add_block_decode_map`; the encode body
     is a CPP tasklet calling `block_float<…>::encode_block` on pointer connectors.
   - `specialize_block_floats_for_target(sdfg, target)`: Phase 3 W2 and warp-cooperative W0, run after offload.
7. **`fp_arena/search/registry.py`**: `to_typeclass` / `key_of` / `is_storage` accept `b<B>e<E>m<M>`; add
   `is_block(key)`.
8. **`fp_arena/search/retarget.py`**: `apply_precision` runs the legality pre-check on BFP pins, applies
   `on_illegal`, passes it on. `apply_target` calls `specialize_block_floats_for_target` after offload, before
   `VectorizeGPU`; with `gpu_vectorize` on and BFP arrays present, warn and skip vectorization in Phases 1-2.
   `_is_fp` already goes through `registry.key_of`.
9. **`fp_arena/search/config.py`**: `ExperimentConfig.block_float_fallback: str = "raise"`; validate that BFP
   keys require `storage_only=True`.
10. **`fp_arena/search/knobs.py`, `fp_arena/search/search.py`**: `_bits` returns fractional
    `bits_per_element` for block keys; exclude block keys from the constants (L210) and scalars domains; fix
    `search.py` L602 to use `_bits` (also fixes the existing `e<E>m<M>` scoring).
11. **`fp_arena/search/timers.py`**: no change if §2's label conventions hold; add a test for them.
12. **`examples/experiment_storage_formats.py`**: `_format_arg` and keys (L245) accept block keys via the
    registry. FORMATS rows e.g. `("b32e8m7", "b32e8m7", "e4m3")` (same 8-bit element), `b16e8m7`, `b32e8m3`
    (MXINT4-like), `b32e8m15`. Add `--bfp-fallback {raise,skip}` (`skip` pins only legal arrays and records
    skipped ones in the CSV). Optional `--readonly-only`: pin `reads − writes` from `read_and_write_sets()`.
13. **`fp_arena/__init__.py`**: export `BlockFloat`, `BlockFormat`, `block_float`, `FPArenaBlockFloat`.
14. **Docs**: README "Types", CHANGELOG.

## 4. Testing

**`tests/test_block_format.py`** (numpy only, fast):
- key parsing/rejection; layout property grid over B, E, M;
- brute-force `Fraction` reference for small formats (e.g. `b4e3m3` over value grids, including ties);
- idempotence `encode(decode(encode(x))) == encode(x)`; canonical `(q, f)` round trip;
- error bound per element: `|x − Q(x)| ≤ 2^(ê−M+1)/2`, or `< 2^(ê−M+1)` on the clamped block max;
- all-zero block; inf/NaN saturation; gradual underflow below `ê_min`;
- tail block with `N % B ≠ 0`; `axis` argument;
- `b32e8m7` vs. a hand-written OCP-MX MXINT8 formula in the normal range.

**`tests/test_block_float_dace.py`**:
- C++ codec through tiny SDFGs (pattern of `_codec_sdfg` in `tests/test_storage_float_dace.py` L27): block
  encode via CPP tasklet, decode via the Python `bfpe` path, bit-exact vs. numpy for several `(B, E, M)`, tail,
  float32 inputs.
- Storage-only end to end (copy of `test_storage_only_computes_at_the_original_type`):
  `C == block_quantize(A) * block_quantize(B)` in fp64, exactly.
- Nested SDFG with full-range and collapsed passes.
- Rejections with clear messages: unaligned nested offset, interstate read, WCR, `preserve_interface=False`,
  a write in Phase 1.
- Staging (Phase 2): partial interior write equals a numpy model that re-quantizes whole blocks; small heat3d
  on CPU equals a numpy emulation of per-step block quantization.
- JSON round trip + pickle; registry round trip; knob ordering; timer classification of the new maps.
- `gpu` marker: codec on `GPU_Global`; offloaded product SDFG; staging on GPU; W2/W0 warp kernels bit-equal to
  the CPU path.

**`tests/test_experiment.py`**: small SDFG with `"b32e8m7"` pins through `run_performance` and `run_error`.

**Real kernels**: `examples/experiment_storage_formats.py --problems hdiff cloudsc --formats e4m3 b32e8m7
b16e8m7 b32e8m3`. Accuracy vs. the CloudSC noise floor (already in the CSV); kernel and `cast_in` time vs. e4m3
and fp64. heat3d and vadv from Phase 2 on.

**Profiling** (inside the uenv):
- `ncu`: `dram__bytes_read.sum` for kernels reading pinned arrays should drop ~8× vs. fp64 for M=7 — the check
  that compression is real.
- Exponent loads should hit L1/broadcast; int8 loads coalesced (consider vector loads); no local-memory spills.
- `cuobjdump -sass`: decode should be I2F + multiply.
- CPU: check decode loops vectorise (`-Rpass=loop-vectorize`).
- Compare one-thread-per-block encode (Phase 1) vs. warp-cooperative encode (Phase 3) in `cast_in`.

**On the cluster** (see the `cscs-cluster` skill; SIGCHLD workaround required under prgenv-nvfortran):

```bash
srun --account=g34 --partition=debug -t 30 -J bfp --uenv=prgenv-nvfortran/26.9 --view=nvfort bash -c '
  eval "$(spack env activate --sh dace)"
  export LD_LIBRARY_PATH="$(dirname "$(clang++ -print-file-name=libomp.so)")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export MPI4PY_RC_INITIALIZE=0 OPENBLAS_NUM_THREADS=1
  cd /ritom/scratch/cscs/ggaio/lo_prec_comp/FP-Arena_
  /ritom/scratch/cscs/ggaio/lo_prec_comp/.venv/bin/python -c "import signal, sys, pytest; signal.pthread_sigmask(signal.SIG_UNBLOCK, [signal.SIGCHLD]); sys.exit(pytest.main(sys.argv[1:]))" \
    tests/test_block_format.py tests/test_block_float_dace.py -m "not gpu"
' > logs/bfp.log 2>&1
```

Use `normal` for CloudSC experiments; logs go to a git-ignored directory; `test_mpfr` failures there are
environmental.

## 5. Phases

1. **Milestone 1 — read-only arrays, CPU first, then plain GPU.** Order: format + numpy reference → header →
   typeclass + registry → exponent arrays → decode lowering → W0 `copy_in` encode → `copy_out` decode → nested
   boundaries (full-range and collapsed only) → legality + `raise`/`skip`. GPU works without special code (the
   encode map is offloaded as one thread per block). Targets: hdiff and CloudSC with `skip` for written inputs.
   **Start with a spike**: run the legality report on CloudSC to count read-only inputs and see how its nested
   SDFGs pass arrays; this decides how much nested-offset work Milestone 1 needs.
2. **Milestone 2 — general writes via W3 staging, CPU and GPU.** Targets: heat3d, vadv, written CloudSC arrays.
3. **Milestone 3 — performance.** Warp-cooperative W0 encode on GPU; in-kernel W1 (CPU) and W2 (GPU, incl.
   range widening) replacing staging where legal; nested SDFGs with unaligned offsets (pass the full exponent
   row + an offset symbol); vectorization compatibility (decode tasklet inside tile ops).
4. **Milestone 4 — search integration.** Block keys as ladder rungs with fractional bits; source knobs first,
   override knobs once writes are efficient; block size as a search dimension or fixed per run.

## 6. Risks

- **Nested SDFG threading in CloudSC**: deeply nested, may pass offset subsets; stride-based inner→outer dim
  matching is fragile. Highest engineering risk → spike first.
- **CloudSC custom offload**: `promote_transients_to_gpu` / `mirror_nontransients_to_gpu` must place the new
  uint8 `_bexp` arrays on the device. Verify early.
- **Imprecise `int_floor` memlet propagation**: DaCe may over-approximate exponent subsets — correct, but may add
  copies or block fusion/offload heuristics.
- **Vectorizer vs. CPP tasklets / custom typeclasses**: BFP disabled under `gpu_vectorize` until Milestone 3.
- **Staging cost for written arrays**: an extra fp64 pass, so BFP on written arrays is slower than fp64 until
  W1/W2 exist; reported numbers must say so. Repeated re-quantization of partial blocks in time loops is a
  semantic change worth surfacing.
- **Warp-cooperative code** depends on DaCe's thread-index mapping (last param → x, offset by range start) and
  on no bounds guard. Both checked at specialisation time; fall back to staging otherwise.

## 7. Open questions

1. Meaning of `M`: magnitude bits (element = M+1 bits, `b32e8m7` = MXINT8; proposed) or fraction bits after
   the leading bit (closer to `e<E>m<M>`)?
2. Block max rounding up to `2^M`: clamp (MX; proposed) or bump the exponent?
3. NaN/inf: saturate like StorageFloat (proposed) or reserve the all-ones exponent as a NaN block (E8M0)? Is
   losing −0 acceptable?
4. Shared exponent: `floor(log2 amax)` (MX) or a variant that avoids the clamp?
5. Partial-block writes re-quantize unwritten lanes: acceptable as v1 semantics?
6. Written arrays in v1: staging, or just `skip` / fall back to a StorageFloat in experiments?
7. Block size fixed per run or a search dimension? Is 2D tiling ever wanted?
8. Is vectorization compatibility needed early? (The storage experiment disables it by default.)
9. Minifloat elements with a shared scale (MXFP8/MXFP4, e.g. `b32e8:e4m3`) later? The design allows it: the
   element codec becomes `storage_float<e,m>` scaled by the block exponent.
10. Default `on_illegal`: `raise` (library) vs. `skip` (experiment script)?
