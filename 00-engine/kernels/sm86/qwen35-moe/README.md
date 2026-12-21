# Qwen3.5 on SM86

This directory builds a static x86-64 Linux inference executable for single-file Qwen3.5 dense and sparse MoE GGUF v3 text models. The host uses NASM and Linux syscalls. The GPU kernels use hand-assembled SM86 instructions. Phase 07 supplies the NVIDIA driver transport, instruction definitions and shared math kernels. The build and runtime require no CUDA compiler, CUDA runtime or C library.

```sh
make
make verify DISASM=/usr/bin/nvdisasm
build/qwen35 -m "$MODEL" --inspect
build/qwen35 -m "$MODEL" --gpu 1 -p "Name the capital of France." --no-think -n 24
build/qwen35 -m "$MODEL" --gpu 1 --kv-fp16 --max-seq 65536 --chat
build/qwen35 -m "$MODEL" --gpu 1 -p "Invent a flower name." -n 20 \
  --temp 0.7 --top-k 40 --top-p 0.9 --seed 42 --repeat-penalty 1.1
```

On one RTX 3090 the 35B model averaged 5,609.52 tok/s at pp512 and 224.55 tok/s at tg64, compared with 5,111 and 154 tok/s for the pinned CUDA build. The 0.8B model averaged 28,936 tok/s at pp512.

The GPU ordinal follows PCI bus order. On the test rig, GPU 1 is the RTX 3090 at `0000:41:00.0`. NASM, GNU ld and awk build the executable. The verification target also uses binutils, Python 3 and `nvdisasm`. The same-device throughput, per-stage timings and numerical results are in [REPORT.md](REPORT.md).

## Inference

The loader uploads the native GGUF blocks and builds an aligned signed-byte view of supported Q8 layer weights once. Prefill processes up to 512 tokens per chunk. Dense Q8 projections use `IMMA.16832.S8.S8` with per-block activation scales. The dispatcher chooses 64x128, 64x64 or 16x16 split-K tiles according to the available work. The scaled shared-expert residual and small batches can use FP16 HMMA or GEMV.

A three-pass GPU router groups selected tokens into compact expert descriptors. For Q4_K Gate and Up, two groups of four warps share an activation tile, accumulate both projections in FP32 and combine their results with SwiGLU in shared memory. The grouped Q5_K Down kernel applies router weights. A separate scatter adds the outputs in rank order. Expert tiles with up to 16 assigned tokens use a narrower HMMA path.

Gated DeltaNet prefill keeps eight state columns per warp in registers. Convolution and recurrent state remain FP32. Full attention stores FP16 K and V by default. The 256-channel FP16 attention kernel evaluates complete aligned 16-query tiles with causal HMMA and online softmax. The vector path handles offsets and tails outside that geometry. Both apply the model's partial RoPE and sigmoid gate. For a single query at position 1,024 or later, eight CTAs split the FP16 cache across 32 warps per head, then merge their online softmax results.

Decode reuses a persistent on-device graph with a single submission per token. Compatible Q8 projections, routed Q4_K Gate and Up, and the Q6_K output head consume per-block Q8 activations with signed DP4A. The router preserves lower expert IDs on ties.

## Options

| Option | Behavior |
| --- | --- |
| `--kv-fp16`, `--kv-fp32` | Select the precision of the attention cache. FP16 is the default. |
| `--max-seq N` | Allocate up to 65,536 positions. The default is 4,096. If the attention cache does not fit, the error names the largest `--max-seq` that fits in the free VRAM. |
| `--prefill-chunk N` | Set the maximum prompt chunk from 1 to 512 tokens. |
| `--prefill-imma`, `--prefill-hmma` | Select the default packed Q8 path or the original floating-point projection path. |
| `--no-kq-gemm` | SM86/SM89: run K-quant projections on the previous kernels, without the int8 GEMMs and GEMVs on the stored GGUF blocks, the combined alpha and beta projection, or the Q8_1 copy from general-width norms. For comparisons. |
| `--temp T` | Zero selects device greedy argmax. Positive values enable sampling. |
| `--top-k K`, `--top-p P` | Keep the highest K logits, then the shortest prefix whose mass reaches P. Defaults are 40 and 1. K=0 includes the entire vocabulary. |
| `--seed N` | Repeat a sampling stream with a seed from 0 to 4,294,967,295. The unseeded sampler uses Linux `getrandom`. |
| `--repeat-penalty R` | Apply a positive sign-aware penalty once per distinct ID in the last 64 committed tokens, including the prompt. The default is 1. |

Chat accepts one user message per line. `/stats` prints the position, capacity, layer counts and allocated state bytes. `/clear` resets the conversation and recurrent state. `/quit` exits. The default template opens a reasoning block. `--no-think` closes it before generation. `--raw` accepts preformatted text and Qwen control tokens.

## Prefill without generating a token

With `--serve-abi`, send `BEGIN` with a zero token limit and the usual
temperature and prompt. The engine tokenizes and prefills as usual, then
returns `READY` with prompt and cached token counts. It skips the output
head and leaves the sampler's random stream untouched. `NEXT` returns
`END`. A new `BEGIN` can replace the request directly, or `CANCEL` can
release it.

Build with `-DSERVE_PREFIX` to warm the Qwen4 prompt checkpoint for a
later request. Without a checkpoint, prefill alone does not enable KV
reuse. This is a pipe operation; HTTP requires a positive token limit.
Run `make test-serve-replay` on Linux x86-64 without a GPU.

## Greedy pipe lookahead

Build with `SASS_DEFINES=-DABI_AHEAD`. The engine can submit one more
greedy step before detokenizing and writing the current piece.
It fences before processing any new command, including cancellation and
EOF. Cancellation can waste one step. MTP and sampling stay synchronous.
Run `python3 -B tests/test_serve_replay.py` for the host protocol test.

## Repeat a raw serving prompt

Build with `make BUILD=build/replay SASS_DEFINES=-DSERVE_REPLAY` and use
`--serve-abi`. An identical, nonempty BEGIN reuses the last prompt's token
IDs after an exact byte comparison. Temperature and generation limits are
read on every request. This saves tokenization only: the model still runs
prefill and READY reports zero cached KV tokens.

The process retains up to 128 KiB of raw prompt data. Use one process per
trust boundary. Run `python3 -B tests/test_serve_replay.py` without a GPU
to compare prefill IDs, encoder calls and reply bytes with the default path.

## Optional SM120 DeltaNet tails

Build with `make BUILD=build/wy-tail SASS_DEFINES="-DSASS_SM120 -DWY_MASK_TAIL"`
to keep WY prefill for eligible batches of at least 64 tokens that end
between 32-token records. For batches of 64–127 tokens, C2 resumes from the
WY state for 1–6 leftover rows; for 128–255 tokens it takes 1–9 rows.
Otherwise the last WY record masks missing rows. These cutoffs were measured
on an RTX 5060 Ti. The default build still uses C2 for the entire partial batch.

Run `make test-wy-tail` with NumPy and nvdisasm to check the assembled kernels
against the reference recurrence and verify the paired gate projection without a GPU.

## Optional GPU top-2 sampling

Build with `make SASS_DEFINES=-DRESIDENT_TOP2`. For CLI generation only, with
top-k 2, top-p 1, repeat penalty 1 and temperatures from 2^-12 through
2^12, two GPU passes replace decode argmax and also sample the first
prompt logits. The device keeps the two best finite logits in host heap
order, advances xorshift64* and writes only the selected ID to host memory.

The draw uses the high 24 random bits and FP32 exponential. Within 2^-17
of the cumulative mass boundary, the device returns a retry marker without
advancing its state. The original FP64 host sampler then handles that draw
and restores the advanced state to the device. Other distributions, the
serving ABI and failed scratch allocation use the original path.

`make test-resident-top2` exercises both assembled passes with NumPy and
nvdisasm. For a model comparison, add `-DRESIDENT_TRACE` to the enabled
build to report the first completed device draw on stderr. Compare stdout
with a default build using identical arguments, for example:

```sh
build/qwen35 -m "$MODEL" --ple-gguf "$PLE" --gpu "$GPU" --no-mtp --kv-fp16 \
  --max-seq 4096 --token 42 -n 2048 --temp 0.7 --top-k 2 --top-p 1 --seed 42
```

## Diagnostics

```sh
build/qwen35 -m "$MODEL" --tokenize --raw -p "Hello"
build/qwen35 -m "$MODEL" --gpu 1 --input-ids prompt.u32 --dump-logits > logits.f32
build/qwen35 -m "$MODEL" --input-ids response.u32 --detokenize
build/qwen35 -m "$MODEL" --gpu 1 --bench
python3 tests/test_model.py build/qwen35 --gpu 1
python3 tests/test_parity.py build/qwen35 "$MODEL" --gpu 1 --kv-fp16 --dense "$DENSE_MODEL"
python3 tests/test_chat.py build/qwen35 "$MODEL" --gpu 1 --kv-fp16 --long-tokens 8192
python3 tests/test_sampling.py build/qwen35 "$MODEL" --gpu 1
make test-long-prefill MODEL="$MODEL" GPU=1 [PLE="$PLE"]
make test-mtp MODEL="$QWEN4" PLE="$PLE" GPU=1
make SASS_DEFINES=-DSASS_SM120 test-mtp MODEL="$QWEN4" PLE="$PLE" GPU=1
```

`--tokenize` emits decimal IDs. Token-ID files use little-endian unsigned 32-bit integers. `--tokens` prints generated IDs and `--dump-logits` writes the final full-vocabulary FP32 vector. Tokenization and detokenization run on the host. `--bench` times prompt processing at 128 and 512 tokens and generation at 64 and 128 tokens after warmup. The report includes the commands for hardware timestamps and pinned CUDA reference checks.

Add `--check-repeat` to `tests/test_long_prefill.py` to require bit-identical logits
across three fresh runs with the default chunk before comparing chunk sizes.

For Qwen4-35B-A3B on SM86, `make SASS_DEFINES=-DQ4_WIDE_PLE`
batches the two BF16 PLE projections and fuses the gate with normalization
during two-row MTP verification. Ordinary prefill keeps its own arithmetic,
even for two rows. Run `make test-ple-rows` to compare projection, gate and
convolution inputs against the per-row path on CPU.

## Qwen4 resident prompt checkpoint

Build with `make BUILD=build/prefix SASS_DEFINES=-DSERVE_PREFIX` and launch
`build/prefix/qwen35 -m "$MODEL" --ple-gguf "$PLE" --gpu 0 --serve-abi`.
BEGIN retains up to two checkpoints on one token path: the latest prompt
and its most recently extended chunk-aligned ancestor. READY reports the
longest reusable token count. An exact match skips prefill. A divergent
suffix can reuse the ancestor without changing prefill chunk boundaries.
Returning to the ancestor invalidates its old child before decode can
overwrite the shared KV rows. NEXT and CANCEL preserve the remaining path.

Both endpoints share the original KV rows. Each checkpoint requires an extra
`nlinear * (conv_bytes + ssm_bytes) + 40 * hc_dim` bytes of VRAM before
allocator rounding for DeltaNet, PLE history and the final residual.
The second allocation is lazy: if it fails, only the latest prompt is
saved. Failure of the first disables reuse. A hit runs the head only for
a positive token limit.
Use one process per trust boundary: timings and cached counts reveal reuse.

Run the controller test without a GPU:

```sh
mkdir -p build
nasm -Werror -felf64 -I./ tests/test_serve_prefix.asm -o build/prefix-test.o
ld -z noexecstack build/prefix-test.o -o build/prefix-test
build/prefix-test
```

For hardware verification, send the same greedy BEGIN twice in one process,
consuming NEXT through END each time. Check the second READY for a full hit
and compare every TOKEN frame with a stock cold run using identical MTP,
context and prefill options.

## Demand-backed KV planes

Build with `SASS_DEFINES=-DPAGED_KV` and run with `--no-mtp`. Reserve the
full virtual address range but populate K and V in 1 MiB increments before
issuing a graph. Cover a known multi-chunk prompt before its first
chunk, mapping up to eight increments per plane at once. Decode still
grows the cache on demand. Only a backing allocation rejected before mapping
is retried in 1 MiB pieces. The last mapping is rounded to 4 KiB. Chat /stats includes
the mapped KV bytes. Mappings are retained across /clear; no eviction or
cross-request sharing. Only active when MTP is **off**. With MTP the engine
allocates the full cache at startup. Demand backing can instead run out of
VRAM during prefill or generation: `fail_gpu` terminates the process before
launching the next graph. These runs use 4 KiB GPU pages, even for
long contexts where eager allocation can use 2 MiB pages.

Run `make test-kv-cover` on Linux x86-64 to check coverage and handle cleanup without a GPU.

## Two-row Q6_K projection (SM86/89)

Build with `-DQ4_BATCH_HEAD` to assemble `k_gemm_q6_k_q8_1_b2`.
It uses the Q6_K matvec parameter layout with flags set to zero.
Pass two contiguous Q8_1 activation rows and their scales, a shared Q6_K
matrix, and space for two contiguous FP32 result rows. The input width
must be divisible by 256. This adds the kernel only; single-request
dispatch is unchanged.

Check the output bounds and compare both rows bit for bit against separate
matvec launches, including a zero input in either slot:

```sh
make test-batch-head
```

## Persistent GPU runtime: Q6_K projection and greedy winner selection

On SM86/89 build with `SASS_DEFINES=-DQ4_PERSIST` and use `--no-mtp`
for greedy CLI decoding. A fixed grid walks vocabulary rows and writes
one (score, ID) per CTA. The final reduction reads all 1,024 pairs and
uses the lower ID on ties. The stock path still handles normal 128-pair
reductions. Eligibility requires contiguous Q6_K rows matching the model width
(210 bytes per 256 columns) and at least 4,096 rows. Both RMS and HC heads use the same
normalization as ordinary projection. Reuse the fused Q8_1 output from
RMSNorm; the HC path quantizes fresh FP32 values. Sampling, logit dumps and the
resident ABI require full scores and retain their original path.
This targets single-request greedy runs without MTP (for example,
models lacking a draft head). It does not accelerate default Qwen4 MTP.
For a vocabulary of 248,320, this stage writes 8,192 bytes of candidates
instead of 993,280 bytes of FP32 scores. The logits buffer remains allocated
for other paths. This reduces intermediate writes, not reserved VRAM.
Run `make test-persistent` on the host. This covers the output layer;
whole-model GPU scheduling is a separate feature.
