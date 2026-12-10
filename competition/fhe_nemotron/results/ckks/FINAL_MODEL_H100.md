# Submitted checkpoint under CKKS on one H100 (HEonGPU), 2026-12-10

The submitted checkpoint passes the CKKS check on an H100 under its own out-of-sample P2 circuit. Layer-0 Mamba-2,
layer-1 MLP, layer-12 decode attention and a 4-layer encrypted stack all stay below 1e-4 max abs error against the
PyTorch student. The 42-layer arithmetic sum is 31.7 s/token online, or 36.0 s with the SSM state refresh. That is
3.59x faster than the first H100 circuit (58d716cd).

Weights: `mbdalpha/nemotron-3-nano-4b-fhe` @ `028bf61efe95ac2543b7d01eaa7e7c9d4381da48` (private), loaded from HF
inside the export container. Circuits: `results/full/p2-fhe-circuit-config.json` (sha256 `4de5848f...`) and
`results/full/p2n0-fhe-circuit-config.json` (`35c40fa5...`). They are byte-identical to `circuits/p2.json` and
`circuits/p2n0.json` in that HF revision. Code: verifier from `dc0184e6` (slim(14) bootstrapping, `--correct-sites
gated,cubic`), unchanged, plus the commit that adds this file. That commit ships the final configs in the Modal image
and adds `--commit` progression rows to `summarize-gpu`. Receipts record `git.commit: null` because the container
has no `.git`.

No ReLU^2 or SiLU was refit. P2 holds only attention exact, so every block's `exact_op_refit` is null, and ReLU^2,
the Mamba SiLUs, the norms and the decays run on the circuit's own degree-127 / degree-15 coefficients, calibrated by
WS2 on the trained weights. Decode attention still refits its shift, exp domain and 1/Z on the decode row, as in
every earlier receipt.

Pass rule: max abs < 1e-4 or relative L2 < 1e-4, as before. Prompt: 26 tokens (`export_ckks_blocks.DEFAULT_PROMPT`);
attention decodes the last token against an encrypted 25-token KV cache. Each receipt times three online passes, with
spread under 2%.

## P2 (the submitted circuit)

`receipt_final-p2-blocks-gpu.json`, `receipt_final-p2-stack-gpu.json`:

| Block | max abs | rel L2 | online s | on-the-fly s | bootstraps |
| :-- | --: | --: | --: | --: | --: |
| Mamba-2 layer 0 | 1.57e-6 | 2.63e-5 | 1.01 | 1.79 | 4 |
| MLP layer 1 | 6.17e-6 | 8.42e-5 | 0.43 | 1.31 | 1 |
| Attention layer 12 (decode, context 26) | 2.65e-6 | 5.54e-7 | 0.79 | 1.93 | 1 |
| Stack 0-3, final layer | 1.28e-5 | 1.10e-4 | 4.70 total | 6.70 total | 13 |

Stack per layer (max abs): 1.53e-6, 5.33e-6, 1.15e-5, 1.28e-5. One encrypted token runs through the four layers and
is never decrypted between them. The stack's last layer passes on max abs; its rel L2 is 1.1e-4.

In the stack, an MLP layer takes 1.03 s against 0.43 s as a block, and Mamba layer 2 takes 1.56 s. The stack's
diagonals do not fit in VRAM next to the keys, so its online pass still GPU-encodes 12,855 diagonals. The block
latencies pre-encode every diagonal, and the 42-layer sum uses them.

SSM state, layer 0: max abs 4.0e-4 at rel L2 9.1e-7 after the step and 3.9e-4 / 8.0e-6 after its refresh (passes on
rel L2, as in every earlier receipt). One state refresh event (30 ciphertexts) measures 1.87 s and serves 9 tokens.

## P2n0 (no Newton step in the norms)

`receipt_final-p2n0-blocks-gpu.json`:

| Block | max abs | rel L2 | online s | bootstraps | levels left at the block's refresh |
| :-- | --: | --: | --: | --: | --: |
| Mamba-2 layer 0 | 4.07e-6 | 2.46e-5 | 1.07 (P2: 1.01) | 4 | 4 (P2: 2) |
| MLP layer 1 | 1.14e-5 | 1.64e-4 | 0.46 (P2: 0.43) | 1 | 5 (P2: 3) |
| Attention layer 12 | 1.30e-5 | 1.39e-6 | 0.81 (P2: 0.79) | 1 | 6 (P2: 4) |

All three pass, the MLP on max abs only. P2n0 is not faster on the H100: 33.5 s/token against 31.7 s for P2.
Dropping the Newton step saves 3-6 ciphertext products per block and 2 levels per norm. In this block-local circuit,
those 2 levels arrive unused at the next refresh. Every block still needs its one refresh for the degree-127
activation (or the gated refresh in Mamba), so the bootstrap count is unchanged (175 per token with state refresh).
The ops between the norm and that refresh now carry 2 more RNS limbs, and that costs more than the removed products
save. Mamba norm + in_proj goes from 151 to 174 ms, attention's projections from 218 to 242 ms. WS2's 763 levels / 70
refreshes for P2n0 count levels packed across blocks. This circuit refreshes per block, so the saving would need a
cross-block refresh schedule (or a `drop_to` after each norm) to turn into fewer bootstraps. P2n0 also loses quality
(WikiText ppl 14.42 vs 14.12, fresh_eval_v1 21.6 vs 25.6; `results/full/SUMMARY.md`), so P2 stays the submitted
circuit.

## Progression on one H100

`gpu_summary_final.json` (`progression`, in order; the final rows carry the HF model revision). The 42-layer columns are arithmetic sums of measured per-layer
latencies (21 Mamba + 17 MLP + 4 attention), not a measured 42-layer run:

| Config | Commit | Weights | Mamba / MLP / attn online, s | 42-layer s/token | + state refresh | Speedup | Bootstraps/token | Stack 0-3 s (final max abs) |
| :-- | :-- | :-- | :-- | --: | --: | --: | --: | :-- |
| P1c channel-major | 58d716cd | P1c pilot | 2.76 / 0.45 / 0.77 | 68.6 | 129.3 | 1.00x | 765 | 8.89 (3.5e-5) |
| P1c state-major | 080b3252 | P1c pilot | 1.16 / 0.45 / 0.78 | 35.2 | 49.7 | 2.60x | 308 | 5.30 (3.1e-5) |
| P1c Tier 1+2 | dc0184e6 | P1c pilot | 0.88 / 0.29 / 0.80 | 26.7 | 31.1 | 4.16x | 175 | 4.10 (5.8e-6) |
| P2 Tier 1+2 | dc0184e6 | P1c pilot | 1.05 / 0.44 / 0.81 | 32.9 | 37.3 | 3.46x | 175 | 5.18 (2.5e-5) |
| **P2, submitted** | 028bf61e | final | 1.01 / 0.43 / 0.79 | **31.7** | **36.0** | **3.59x** | 175 | 4.70 (1.3e-5) |
| P2n0 | 028bf61e | final | 1.07 / 0.46 / 0.81 | 33.5 | 37.9 | 3.42x | 175 | not run |

Regenerate with

	python verify_ckks_blocks.py summarize-gpu --baseline p1c_channel_major --out results/ckks/gpu_summary_final.json \
		--config p1c_channel_major=results/ckks/receipt_p1c-blocks-gpu.json --commit p1c_channel_major=58d716cd \
		--config p1c_state_major=results/ckks/receipt_p1c-statemajor-gpu.json --commit p1c_state_major=080b3252 \
		--config p1c_tier12=results/ckks/receipt_p1c-tier12-gpu.json --commit p1c_tier12=dc0184e6 \
		--config p2_tier12=results/ckks/receipt_p2-tier12-gpu.json --commit p2_tier12=dc0184e6 \
		--config final_p2=results/ckks/receipt_final-p2-blocks-gpu.json --commit final_p2=028bf61e \
		--config final_p2n0=results/ckks/receipt_final-p2n0-blocks-gpu.json --commit final_p2n0=028bf61e \
		--stack p1c_channel_major=results/ckks/receipt_p1c-stack-gpu.json \
		--stack p1c_state_major=results/ckks/receipt_p1c-statemajor-stack-gpu.json \
		--stack p1c_tier12=results/ckks/receipt_p1c-tier12-stack-gpu.json \
		--stack p2_tier12=results/ckks/receipt_p2-tier12-stack-gpu.json \
		--stack final_p2=results/ckks/receipt_final-p2-stack-gpu.json

The final weights run P2 1.04x faster than the P1c pilot weights under the same code (32.9 -> 31.7 s/token). The
circuit and the bootstrap count are the same, so the gap is per-op timing across containers; treat it as noise rather
than a gain.

## SIMD multi-token batching: not run

Packing B tokens into one ciphertext would not keep the per-block latency, because one token already fills the slots.
The MLP's intermediate vector (12,544 entries, padded to 16,384) is written in the replicated layout down_proj reads:
each 4,096-slot block holds one 2,048-entry chunk twice, so it spans all 32,768 slots (`ws5_gpu_verify.cpp`,
`struct MLP`). Mamba's state-major packing spends 30 full ciphertexts on one token's SSM state. B tokens would take B
times the ciphertexts on those paths, or a new matvec layout with tokens along the slots. Neither fits in a short,
clean receipt, so the H100 budget went to the parity receipts.

## Runs and spend

Strictly one container at a time, in this order (wall time from the `[ledger]` lines):

| Run | CPU export | H100 verify |
| :-- | --: | --: |
| `final-p2-blocks-gpu` | 216 s | 50 s |
| `final-p2-stack-gpu` | 57 s | 75 s |
| `final-p2n0-blocks-gpu` | 95 s | 51 s |

176 H100 container-seconds and 368 CPU container-seconds come to about $0.35 at Modal list prices (estimated; the
05:00 UTC hour had not posted to `modal billing report` when this was written).

	modal run competition/fhe_nemotron/ckks_verify/gpu/modal_gpu.py::campaign --runs "--layers 0,1,12 --attn-decode \
		--model mbdalpha/nemotron-3-nano-4b-fhe --revision 028bf61efe95ac2543b7d01eaa7e7c9d4381da48 \
		--fhe-config /cfg/final-p2-fhe-circuit-config.json --tag final-p2-blocks-gpu --online-repeats 3 \
		--boot-preset slim --correct-sites gated,cubic"

The stack run uses `--layers 0,1,2,3 --stack --tag final-p2-stack-gpu`, and the P2n0 run uses
`--fhe-config /cfg/final-p2n0-fhe-circuit-config.json --tag final-p2n0-blocks-gpu`.
