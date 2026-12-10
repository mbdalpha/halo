# Cheddar on 4 and 8 H100s of one node, 2026-12-10

One encrypted token now runs through all 42 P3 layers on 8 H100s of one NVLink node in **13.76 s** (0.0727 tok/s),
or **13.95 s** with the SSM state refresh. On 4 H100s it takes **15.37 s** (15.71 s with the refresh). The one-GPU
Cheddar receipt took 23.17 s (24.44 s), so 8 GPUs give 1.68x online and 1.75x with the refresh. The Day-1 baseline
was 129.3 s/token, so the 8-GPU run is 9.4x faster.

The decrypted next token is ` This` in every run, the PyTorch chain's top-1, and the top-5 match in order.

The work that splits across GPUs scales: the matvecs, their just-in-time diagonal encodes, the Mamba scan and the
state refresh. The token as a whole scales less. At one GPU, 9.6 s of the 22.0 s token is work that GPU 0 does
alone: 170 bootstraps, the degree-127 activations, the norms and the attention stages. No GPU count gets the token
below that 9.6 s.

Weights: `mbdalpha/nemotron-3-nano-4b-fhe` @ `028bf61efe95ac2543b7d01eaa7e7c9d4381da48`, P3 circuit, chain
`bootparam_40_l18_stc_first_h192.json` (secret weight 192, 15 usable levels, log PQ 1742). Library: Cheddar `ddca3f3c`
with `ckks_verify/cheddar/patches/multi_device.patch`. Fixtures: the 42-layer P3 fixtures of `receipt_cheddar-hoisted-p3-gpu.json`
on the `ws5-ckks-fixtures` volume. Summary: `multigpu_summary_h100.json`, written by
`ckks_verify/cheddar/multigpu_summary.py`.

## Latency

### The real 42-layer P3 run

One token through 42 layers, never decrypted between layers. Every weight diagonal is encoded just in time
(`--cache-gb 0`), as in the one-GPU receipt. "With refresh" adds the 21 Mamba layers' state refresh, amortized over the
10 tokens one refresh serves.

| Run | s/token | tok/s | s/token with refresh | tok/s with refresh | vs 1x (23.17 s) | vs Day-1 |
| :-- | --: | --: | --: | --: | --: | --: |
| 1x H100, `d2159e6c` receipt | 23.17 | 0.0432 | 24.44 | 0.0409 | 1.00x | 5.6x |
| 1x H100, this branch | 21.98 | 0.0455 | 23.24 | 0.0430 | 1.05x | 5.9x |
| **4x H100** | **15.37** | **0.0651** | **15.71** | **0.0636** | **1.51x** (1.56x with refresh) | 8.4x |
| **8x H100** | **13.76** | **0.0727** | **13.95** | **0.0717** | **1.68x** (1.75x with refresh) | 9.4x |
| 4x H200, Modal upgrade (see below) | 12.81 | 0.0781 | 13.14 | 0.0761 | 1.81x | 10.1x |

Against this branch's own one-GPU run (21.98 s), the speedup is 1.43x on 4 GPUs and 1.60x on 8. The two one-GPU runs
did the same work in different containers. They differ by 5%, the container-to-container spread seen before.

The `gpu="H100:4"` request for the first 4-GPU run came back as 4 H200s (141 GB, faster memory). That receipt is
kept as `receipt_cheddar_multigpu_4xh200.json` with a note, and it is not an H100 number. It also pre-encoded 27% of
the diagonals in the H200s' larger memory. Every H100 run after it asked for `gpu="H100!:N"`, which Modal does not
upgrade, and each container checks its GPU names before it starts.

### Per-layer sums

These are block runs with every diagonal pre-encoded, summed as 21 Mamba + 17 MLP + 4 attention layers, the way the
earlier receipts were. The one-GPU and 4-GPU rows ran in one 4x H100 container, one after the other. Each row is
the recorded pass of 3.

| Run | Mamba / MLP / P2 attn / P3 attn, s | P2 sum | P2 with refresh | P3 sum | P3 with refresh |
| :-- | :-- | --: | --: | --: | --: |
| 1x H100, `d2159e6c` receipts | 0.403 / 0.187 / 0.265 / 0.342 | 12.70 | 13.96 | 13.01 | 14.27 |
| 1x H100, same container as 4x | 0.416 / 0.197 / 0.272 / 0.348 | 13.19 | 14.45 | 13.49 | 14.75 |
| **4x H100** | 0.308 / 0.164 / 0.223 / 0.300 | **10.14** | **10.63** | **10.45** | **10.93** |
| 8x H100 | not run | | | | |

Within that container, 4 GPUs make the P2 sum 1.30x faster and the P3 sum 1.29x faster. Against the 12.70 s receipt,
the P2 sum is 1.25x faster. The 8-GPU block runs did not fit the $10 cap after the H200 rerun.
With every diagonal pre-encoded, the matvecs are a small part of a block: 56 of 416 ms in a Mamba block on one GPU.
So the per-layer sums gain less than the measured 42-layer run, where the just-in-time encodes split too.

## Where the time goes

This is the measured 42-layer run's wall time on GPU 0, summed over layers. `matvec` runs from a matvec's input to
its output, with the peers' work, the copies and the joins included. The shared rows split across GPUs. The other rows
run on GPU 0 alone.

| Part | 1x H100 | 4x H100 | 8x H100 |
| :-- | --: | --: | --: |
| matvecs (just-in-time encode, fused products, rotations, NVLink, joins) | 9.81 | 3.11 | 1.96 |
| Mamba scan (30 state ciphertexts) | 2.54 | 0.86 | 0.51 |
| **shared total** | **12.35** | **3.97** (3.11x, 78% efficient) | **2.47** (5.00x, 62% efficient) |
| bootstraps (170, 19.0 ms each everywhere) | 3.22 | 3.25 | 3.23 |
| everything else on GPU 0 | 6.36 | 8.08 | 7.97 |
| **GPU 0 alone** | **9.58** | **11.33** | **11.21** |
| state refresh, per token | 1.26 | 0.35 | 0.19 |

At one GPU, GPU 0's own share is 44% of the token. Keeping that 9.58 s and dividing the shared part by G gives 12.67 s
on 4 GPUs and 11.13 s on 8. No number of GPUs goes below 9.58 s, which would be 2.29x.

The 4-GPU and 8-GPU runs missed that ideal by 2.6 s. GPU 0's own share ran 1.6 to 1.7 s slower than in the one-GPU
container, and the shared part ran at 78% and 62% efficiency, which adds 0.9 s. The slower own share is host-heavy. The Chebyshev coefficients of every activation are rebuilt and
encoded on each token. Per layer, the Mamba activations took 147 ms in the one-GPU container and 171 to 174 ms on the
multi-GPU nodes. The MLP's non-matvec part took 160 ms there and 212 to 214 ms on the multi-GPU nodes. Three
measurements point at the machines, not the split. The bootstraps, which are GPU-bound, take the same 19.0 ms in every
run. The 4x H200 node's MLP part took 163 ms. In the same-container block A/B, 1 and 4 GPUs took 116.5 and 117.9 ms
for the MLP's non-matvec part. That the 4x and 8x H100 nodes have slower hosts is an inference. No run here profiled
the host.

The matvecs split as follows. Each rank encodes its share of the just-in-time diagonals in about the same time: 7.42 s
on one GPU, 2.01 to 2.03 s per rank on 4 and 1.01 to 1.05 s per rank on 8. What does not shrink is the baby steps.
Every GPU forms all of a matvec's baby-step rotations from its copy of x, so the matvec's non-encode, non-product time
stays near 0.8 s (1.37 s on one GPU). The scan splits its 30 state ciphertexts 8/8/7/7 on 4 GPUs and 4 or 3 per GPU on 8.

## How the work splits

- **Matvec giant steps.** Rank r of G takes the contiguous giant steps `[r n / G, (r + 1) n / G)` of a matvec's n. GPU 0
  synchronizes x. Each peer copies x over NVLink and forms its own hoisted baby steps. It then runs its giant steps (its
  own just-in-time diagonals and fused `PAccum`), sums them Horner-wise and rotates the sum into place. GPU 0 copies the
  G - 1 sums back and adds them to its own. Each GPU holds a copy of the bf16 weights (5.9 GiB) and its own rotation keys.
- **SSM state.** State ciphertext k of a Mamba layer lives on rank k mod G for good. Its scan update and its refresh
  run there, in place. GPU 0 sends each scan's four inputs (dt x, B, C, z) and adds the ranks' y z sums.
- **Keys.** Each peer is a session on its own thread and device. It holds the primary's secret, copied through the host
  at startup, and its own evaluation and bootstrapping keys. The patch makes Cheddar's process-wide statics per thread:
  the constant-memory flags, the level-down constants and the Chebyshev basis cache. It gives `UserInterface` a
  secret-import constructor. It gives each thread its own key-sampling generator, so 7 peers build their keys in 38 s
  side by side. With the one shared lock, 3 peers took 67 s. Each device's RMM stream-ordered pool grants the other
  devices access. Peer access between contexts does not cover pool memory, and the first 2-GPU run failed on exactly
  that.

## NVLink transfers

A 256 MiB copy between GPU 0 and any peer runs at 391 to 395 GB/s each way, on both nodes. Peer access holds between
every pair. Per token, GPU 0 receives 2.2 GB on 4 GPUs and 5.1 GB on 8, the matvec sums and the scan sums. Each peer
receives 1.65 GB of matvec inputs and scan inputs. The copies took 16 ms of GPU 0's device time on 4 GPUs and 37 ms on
8. They took 55 to 97 ms per peer. On the critical path that is under 0.15 s per token, about 1%. The cost of the split
is the joins and the repeated baby steps, not the bandwidth.

## Pre-encoded diagonals across 8 x 80 GB

Pre-encoding does not remove the just-in-time tax. Every diagonal of the 42 layers, encoded at its matvec's level, takes
**794 GiB** (244,736 diagonals, measured by encoding one diagonal per matrix). That is more than the node's 640 GiB of
HBM before anything else is on it. After the keys, the Cheddar pool and the weights, 32.3 GiB per H100 is free, about 20
GiB of it for diagonals with the default 12 GiB reserve. Across 8 H100s that is about 160 GiB, or 20% of the diagonals.
On the H200 node, 47 GiB per GPU held 27% of the diagonals. Its per-rank encode time was 1.38 s, against 2.02 s on
the 4 H100s, but the H200's faster memory accounts for part of that.
What removes most of the 7.4 s tax is the split itself. Each of 8 GPUs encodes one eighth, in parallel, in 1.03 s.

## Parity

The rule is max abs error or rel L2 below 1e-4 against the PyTorch student.

| Check | 1 GPU | 4 GPUs | 8 GPUs |
| :-- | :-- | :-- | :-- |
| Mamba layer 0 block, output | 6.9e-6 | 6.7e-6 | |
| Mamba layer 0 block, SSM state, refreshed state (rel L2) | 3.1e-6, 1.7e-5 | 2.9e-6, 1.7e-5 | |
| MLP layer 1 block | 6.1e-6 | 6.1e-6 | |
| P2 attention layer 12 block | 1.7e-6 | 2.1e-6 | |
| P3 attention layer 12 block | 3.5e-5 | 8.0e-5 | |
| 42 layers, layers passing | 27 of 42 | 23 of 42 | 27 of 42 |
| 42 layers, layer 41 rel L2 (fp32 floor 1.92e-4) | 1.99e-4 | 2.05e-4 | 2.01e-4 |
| 42 layers, decrypted top-1 / top-5 | ` This` / same order | ` This` / same order | ` This` / same order |
| 42 layers, KL(PyTorch, decrypted) | 2.5e-8 | 2.6e-8 | 2.5e-8 |

The one-GPU block column is the same container's 1-GPU pass. The `d2159e6c` 42-layer receipt passed 20 of 42 layers.
Between runs, Cheddar's noise moves layers across the 1e-4 line, as before. Each run also checks two things at startup:

- **peer_check.** Each peer rotates, scales and bootstraps a ciphertext from GPU 0, which decrypts it with its own key.
  The max abs error is 5.3e-7 to 5.5e-7 on every peer of every run, the slim bootstrap's error at 0.4.
- **shard_check.** One matvec runs on GPU 0 alone and split over the node, on the same ciphertext. The outputs differ
  by 1.1e-7 to 1.3e-7 on values up to 1.6, which is CKKS noise.

The plaintext stand-in (`gpu/plaintext`) runs the same orchestration on CPU threads. In exact arithmetic, 1, 3, 4 and 8
simulated GPUs give the same outputs and states to 2.5e-14 relative. It now tags every ciphertext with its device thread
and aborts when one is used or released on another. That check caught a peer that labelled its states as GPU 0's.

## Runs and spend

Modal billed **$8.74** for app `ws5-multigpu` (`modal billing report --for today`), one container at a time. No other
app was running when the 8-GPU node started. `modal app list` showed none running at the end.

| Container | Wall | Cost | Result |
| :-- | --: | --: | :-- |
| 2x H100, P2 blocks | 49 s | $0.12 | failed: peer secret copy from GPU 0's pool memory |
| 2x H100, P2 blocks | 139 s | $0.38 | passed, smoke test (receipt not kept) |
| 4x H100, P2 blocks + P3 attention, 1 and 4 GPUs | 486 s | $2.51 | the block receipts above |
| 4x H200 (asked H100:4), 42 layers | 350 s | $1.90 | `receipt_cheddar_multigpu_4xh200.json` |
| 4x H100 (H100!:4), 42 layers | 227 s | $1.17 | `receipt_cheddar_multigpu_4xh100.json` |
| 8x H100 (H100!:8), 42 layers | 425 s with queueing | $2.21 | `receipt_cheddar_multigpu_8xh100.json` |
| 1x H100 (H100!), 42 layers | 179 s | $0.41 | `receipt_cheddar_multigpu_1xh100.json` |
| CPU image builds (3) | | $0.04 | |

Receipts: `receipt_cheddar_multigpu_{1,4,8}xh100.json`, `receipt_cheddar_multigpu_4xh200.json`,
`receipt_cheddar-mg-4xh100-{p2-blocks,p3-attn}-{g1,g4}.json`.

	WS5_MODAL_APP=ws5-multigpu modal run competition/fhe_nemotron/ckks_verify/cheddar/modal_cheddar.py::verify \
		--gpus 8 --timeout 420 --params bootparam_40_l18_stc_first_h192.json --spec "--layers 0,1,...,41 --stack \
		--attn-decode --compact-weights --student-context --model mbdalpha/nemotron-3-nano-4b-fhe --revision \
		028bf61efe95ac2543b7d01eaa7e7c9d4381da48 --online-repeats 1 --boot-preset slim --correct-sites gated,cubic \
		--cache-gb 0 --fixtures-from /fix/final-p3-42layer-gpu/fixtures_final-p3-42layer-gpu \
		--tag cheddar_multigpu_8xh100 --gpus 8"
	python3 competition/fhe_nemotron/ckks_verify/cheddar/multigpu_summary.py

The H100 42-layer runs record one online pass each. The two-pass H200 run's first pass was 3% slower than its second.

## Next levers

- GPU 0's own share is the limit: 9.6 s at one GPU, of which 6.4 s is outside the bootstraps. The activation and norm
  coefficients are constants per layer. Encoding them once, instead of on every token, removes host work from that
  serial share on every node.
- A Chebyshev series splits into independent subtrees over a shared power basis. Those subtrees could run on the
  peers, as the giant steps do.
- Fewer baby steps per GPU (baby about sqrt(n / G)) would trim the matvec time that does not split, about 0.8 s.
