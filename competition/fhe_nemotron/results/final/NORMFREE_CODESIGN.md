# Static RMSNorms and group norms on 028bf61e (2026-12-11)

The question was whether post-training can replace Nemotron-H's norms with static scales. A static norm is degree 0,
`c = median_rms^-1`, folded into the next projection. It costs no CKKS level, so the refresh in front of it goes away.
The base is the locked `mbdalpha/nemotron-3-nano-4b-fhe@028bf61e`, which was never modified or uploaded. Everything
here ran on Modal for $10.31 of a $12 cap, measured as client wall time at list price.

**Verdict.**

- **Static pre-block norms are NO-GO.** All 41 removable pre-norm bootstraps stay. Zero-shot, every pre-norm family
  breaks 028bf61e, even with every other op held exact. 300 steps of TaperNorm-style training with RMS anchoring
  did not make static MLP pre-norms survive.
- **Static Mamba-2 group norms work on 20 of the 21 Mamba layers, at an accuracy cost.** Layer 0 stays soft. This
  removes 40 of the 170 bootstraps, modeled at 5.73 to 4.86 s/token on 8x H100. After 300 training steps the candidate
  is finite on all 64 judged WikiText windows, with ppl 14.44 against 028bf61e's 14.12 under P3. It loses 3.0 points
  on GSM8K and 3.6 on ARC-C against 028bf61e under P3 (one seed, sign test p 0.26 and 0.064). The finite result is
  fragile. 300 more steps with a 10x stronger RMS anchor (run A2) brought back 2 non-finite windows and cost stock
  accuracy.
- **Cheddar is GO for a one-layer check only.** The saving rests on two unmeasured level claims, so a one-layer Cheddar
  check should come first (section "Cheddar"). It is NO-GO for an 8x receipt or for replacing 028bf61e until the
  accuracy gap closes.

## GPU compute probe

Neither Baseten nor Daytona could run training on these keys. Both probes took 5 minutes and left nothing running
(`normfree/compute_probe.json`).

- **Baseten.** The key is valid. `GET /v1/instance_types` lists H100 (1, 2 and 4 GPUs) and RTX-PRO-6000, with no H200
  or A100. `truss train push` (truss 0.18.47, 1x H100, the Halo hopper image) returned 403, "You are not authorized
  for Baseten training". The training project and model lists were empty before and after.
- **Daytona.** The key is valid. The shared snapshot `daytona-gpu` has 1x H100. Creating a sandbox from it in region
  `us` returned 400, "Organization doesn't have GPU credits". Other regions do not have the snapshot.
- **Modal** ran everything, one GPU container at a time, app `fhe-ws2-runner`.

## Which bootstraps a static norm removes

The 129.7-bit 8x H100 P3 receipt (`../ckks/receipt_cheddar_overnight_8xh100_42l_d8.json`) has 170 bootstraps. They
are 149 refresh sites plus 21 correction bootstraps. A soft norm (degree-15 series plus a Newton step) needs more
levels than the residual stream arrives with, so the receipt refreshes the following.

- Each block input after layer 0. That is 20 Mamba, 17 MLP and 4 attention, **41 in all, not 42**. Layer 0's input
  is the fresh encryption.
- The gated product before each Mamba group norm. That is 21 corrected refreshes, 42 bootstraps.

`normfree/scripts/bootstrap_model.py` takes the measured time of each such refresh and adds the norm's own measured
ciphertext work. The norm's work is its phase time less the phase's bootstraps, matvecs and transfers. The script
subtracts that sum from the token. These latencies are modeled, not measured.

| Static family | Bootstraps | 8x H100 s/token, online | with SSM state refresh |
| :-- | --: | --: | --: |
| none (receipt) | 170 | 5.73 | 5.89 |
| attention pre-norms | 166 | 5.62 | 5.78 |
| MLP pre-norms | 153 | 5.28 | 5.45 |
| Mamba pre-norms | 150 | 5.22 | 5.39 |
| all 41 pre-norms | 129 | 4.66 | 4.83 |
| group norms, all 21 | 128 | 4.82 | 5.10 |
| **group norms, layer 0 soft** | **130** | **4.86** | **5.13** |
| pre-norms and group norms | 87 | 3.76 | 4.03 |

The "with refresh" column assumes one more thing. A layer whose gated refresh goes refreshes its SSM state every 6
tokens instead of every 10. That is the WS5 bootstrap audit's rule, tokens per refresh = the gated site's levels left
+ 1, and it is inferred, not measured.

## Only group norms survive zero-shot

`normfree/scripts/sweep.sh` installs P3 on 028bf61e with one family static. P3 is `results/final/p3`: soft norms,
degree-127 activations and staged sq_poly attention. The script calibrates it downstream of itself on 128 corpus calib
rows, then scores it at alpha 1 with no clamp. The scores are WikiText-103 test ppl over 64 windows and KL to the same
weights' stock ops on 24 held-out chat rows. Report: `normfree/sweep/report.json`.

| Variant | Static norms | Bootstraps removed | ppl | Non-finite positions | KL mean |
| :-- | :-- | --: | --: | --: | --: |
| P3 | none | 0 | 14.52 | 0 | 0.050 |
| `s_attn` | attention pre-norms | 4 | fails in calibration, layer 17 attention normalizer a = -2.4e19 | | |
| `s_mlp` | MLP pre-norms | 17 | fails in calibration, all layer 32 attention row sums non-finite | | |
| `s_mamba` | Mamba pre-norms | 20 | 131,494 | 1,019 | 10.2 |
| `s_pre` | all 41 pre-norms | 41 | fails in calibration, layer 9 group norm input non-finite | | |
| **`s_group`** | **group norms** | **42** | **15.91** | **0** | **0.114** |
| `s_pre_group` | both | 83 | fails in calibration, layer 4 group norm input non-finite | | |

**Is it the static norm or the polynomials after it?** `normfree/scripts/isolate.sh` makes one family static and
holds every other op exact, including attention, activations, group norms and decay. Only the soft norms stay
approximate. Report: `normfree/isolate/report.json`.

| Variant | ppl | Non-finite | KL mean |
| :-- | --: | --: | --: |
| soft norms only (`iso_ref`) | 14.13 | 0 | 0.0016 |
| static attention pre-norms | 36.43 | 0 | 0.112 |
| static MLP pre-norms | fails in calibration, layer 14 norm input non-finite | | |
| static Mamba pre-norms | 6,081 | 0 | 6.84 |
| static pre-norms, all | fails in calibration, layer 12 norm input non-finite | | |
| P1 training circuit | 14.51 | 0 | 0.048 |
| P1 with static MLP pre-norms | fails in calibration, layer 14 norm input non-finite | | |
| P1 with static group norms | 15.87 | 0 | 0.111 |

The static pre-norm itself breaks the network. The polynomial ops are not the cause. Stock ppl on these windows is
14.14.

### Variance spread

These are each site's input variances under P3 at 028bf61e, on encrypted positions only, as ratios to the site's
median. They come from the sweep's `p3` variant, `norm_site:*`. Token rms is the square root of the variance ratio.

| Site | Token rms p1 | rms p99 | rms max | Worst layer |
| :-- | --: | --: | --: | :-- |
| attention pre-norm | 0.69 | 1.47 | 11.6 | 12 |
| MLP pre-norm | 0.63 | 1.69 | 9.7 | 13 |
| Mamba pre-norm | 0.53 | 1.92 | 8.7 | 14 |
| group norm | 0.14 | 5.75 | 14.3 | 0 |
| final norm | 0.71 | 1.56 | 2.3 | |

The pre-norms have a tight bulk and rare outliers 9 to 12 times the median. The group norms have a much wider bulk,
yet they are the family that survives.

### Why pre-norms fail and group norms survive

This is inferred from the tables above and the training runs below. A static norm passes a token's amplitude r
through unchanged. The question is what the next op does with r before another norm runs.

- **ReLU² MLP.** The output grows with r², and it adds into the residual stream. With static norms on every MLP, a
  loud token's amplitude follows a quadratic map from layer to layer. Above a threshold it grows doubly
  exponentially, and run B goes non-finite even with ReLU² exact.
- **Attention.** Each score grows with r², which sharpens softmax. The result stays finite but wrong (ppl 36).
- **Mamba.** In y = C (B x), all three factors scale with r, so y grows with r³ until the group norm. P3's polynomial
  group norm then sees variances up to 3e29 times its median.
- **Group norm.** It feeds out_proj and then the residual, which is linear in r. A soft pre-norm comes before the
  next nonlinearity and renormalizes the token.

Removing LayerNorm by fine-tuning has worked on GPT-2, whose GELU MLP is close to linear for large inputs. That is
consistent with this account, but this work did not test it.

**BOS and the prefix.** P3 already runs the first 5 tokens in plaintext with exact norms. So the BOS token and the
first few tokens, where Heimersheim (2024) found the outliers, never reach a static norm. The outliers above sit at
positions 5 and later. A 1-token prefix changes soft P3 by -0.02 ppl (14.50). Static pre-norms fail with a 1-token
prefix as they do with a 5-token one. Giving the first tokens their own scale is necessary but not sufficient.

## Training

`train_fhe_distill.py` has two new flags. `--taper-norms SITES` ramps alpha from 0 to 1 on those norms only, and
every other op holds alpha 1 from step 0. `--rms-weight` adds `L_rms`, the mean of `(sqrt(v) c - 1)^2` over each
tapered norm's encrypted tokens. Both runs start from 028bf61e (`/mnt/fhe/runs/full-p1/checkpoint`). The teacher is
the base model `dfaf35de`, with forward KL on every position. Half the micro-batches run stock ops as the anchor.
Each step is 16 rows of the WS3 corpus, past the 32,000 rows the full run used. The learning rate is 1.5e-5 with
cosine decay. The circuit is P1 with the target norms static: soft norms, static decay, and exact activations and
attention. It refits at 25, 50 and 75%, with tapered norms calibrated at their current alpha.

### Run A, group norms

300 steps, with alpha ramping over 120 of them, `L_rms` weight 0.05, Modal $2.41. Log:
`normfree/train/group/train_log.jsonl`. h is the normalized amplitude `sqrt(v) c` at the group norms.

| Steps | alpha | circuit KL | stock KL to base | L_rms | h p99 | h max | non-finite rows |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| 0-25 | 0.10 | 0.068 | 0.033 | 0.060 | 3.86 | 7.2 | 0/200 |
| 50-100 | 0.62 | 0.093 | 0.046 | 0.053 | 3.25 | 6.4 | 0/400 |
| 150-200 | 1 | 0.108 | 0.042 | 0.047 | 3.10 | 5.8 | 1/400 |
| 250-300 | 1 | 0.103 | 0.038 | 0.046 | 3.01 | 5.8 | 2/400 |

At recalibration, the group norms' token rms p99 fell from 5.63 to 4.11 times the median, and the maximum from 10.7
to 9.2. The circuit KL was still falling at step 300, so the run had not plateaued.

### Run A2, group norms continued

Run A2 is 300 more steps from run A's checkpoint. Alpha is 1 from step 0, layer 0's group norm stays soft in the
training circuit, the rows are fresh (past row 36,800), and the `L_rms` weight is 0.5. Modal $2.52. Log:
`normfree/train/group2/train_log.jsonl`.

| Steps | circuit KL | stock KL to base | L_rms | h p99 | h max | non-finite rows |
| :-- | --: | --: | --: | --: | --: | --: |
| 0-25 | 0.095 | 0.041 | 0.027 | 1.88 | 3.4 | 0/200 |
| 100-150 | 0.102 | 0.048 | 0.018 | 1.63 | 2.9 | 0/400 |
| 250-300 | 0.092 | 0.041 | 0.017 | 1.65 | 2.9 | 1/400 |

h is lower than in run A because layer 0's group norm, the widest one, is now soft and normalizes. The anchor
tightened the remaining group norms further. Under P3 with static group norms and layer 0 soft, the diag ppl went
from 14.85 to 14.92 and the KL to its own stock ops from 0.068 to 0.060. The judged eval below is worse on every
count.

### Run B, MLP pre-norms

300 steps, with alpha ramping over 150 of them, `L_rms` weight 1.0, Modal $2.47. Log:
`normfree/train/mlp/train_log.jsonl`.

| Steps | alpha | circuit KL (finite rows) | L_rms | h p99 | h max | non-finite rows |
| :-- | --: | --: | --: | --: | --: | --: |
| 0-25 | 0.08 | 0.071 | 0.019 | 1.67 | 2.40 | 0/200 |
| 25-75 | 0.33 | 0.086 | 0.017 | 1.70 | 2.05 | 1/400 |
| 75-110 | 0.61 | 0.094 | 0.017 | 1.75 | 2.16 | 16/280 |
| 110-150 | 0.86 | one row at 2.3e10 | 0.017 | 1.73 | 2.27 | 87/320 |
| 150-200 | 1 | 0.102 | 0.015 | 1.66 | 2.12 | 175/400 |
| 250-300 | 1 | 0.098 | 0.013 | 1.66 | 2.11 | 121/400 |

`L_rms` cut the largest MLP-input rms from 4.7 to about 2 times the static target within 20 steps. Rows still went
non-finite from alpha 0.45 on (step 68), and both recalibrations at alpha 1 failed on non-finite inputs. The first
was at layer 14 in 85 of 31,058 positions, the second at layer 16 in 21. The non-finite share at alpha 1 fell from
44% to 30% over the last 150 steps. That is a trend, not convergence. Calibrated under P3, the final weights give ppl
132,631 with static MLP pre-norms (KL 10.5). They also give 9,171 non-finite positions under soft P3, so they are
worse than 028bf61e on every circuit. NO-GO, and nothing from run B was judged.

## Judged eval

The judged set is eval_fhe's seed-0 items: GSM8K (200), ARC-C (250) and WikiText-103 (64 windows), the items of
`P3_GAP_ABLATION.md`. Scoring ran on a pinned H100 with `results/final/scripts/p3_exact_ops.py`, the hardware of
that ablation. 028bf61e's P3 and stock rows are that ablation's arms. Each circuit was calibrated on the weights it
scores, on an H200. Deltas pair items, with a two-sided exact sign test.

| Weights, circuit | GSM8K | ARC-C | WikiText ppl | Non-finite windows | vs 028bf61e P3, GSM8K / ARC-C (+gained/-lost, p) |
| :-- | --: | --: | --: | --: | :-- |
| 028bf61e, stock ops | 91.5 | 86.0 | 13.684 | 0 | +4.0 (+13/-5, 0.096) / +3.6 (+14/-5, 0.064) |
| 028bf61e, P3 | 87.5 | 82.4 | 14.119 | 0 | |
| 028bf61e, P3 with static group norms | 83.0 | 80.4 | inf | 1 | -4.5 (+10/-19, 0.14) / -2.0 (+7/-12, 0.36) |
| 028bf61e, P3 with static group norms, layer 0 soft | 85.0 | 79.6 | inf | 1 | -2.5 (+10/-15, 0.42) / -2.8 (+6/-13, 0.17) |
| run A, P3 with static group norms | 84.0 | 79.2 | inf | 1 | -3.5 (+10/-17, 0.25) / -3.2 (+5/-13, 0.096) |
| **run A, P3 with static group norms, layer 0 soft** | **84.5** | **78.8** | **14.439** | **0** | -3.0 (+7/-13, 0.26) / -3.6 (+5/-14, 0.064) |
| run A, stock ops | 90.0 | 84.4 | 13.776 | 0 | vs 028bf61e stock: -1.5 (+5/-8, 0.58) / -1.6 (+2/-6, 0.29) |
| run A2, P3 with static group norms, layer 0 soft | 82.5 | 80.0 | inf | 2 | -5.0 (+8/-18, 0.076) / -2.4 (+6/-12, 0.24) |
| run A2, stock ops | 88.0 | 83.6 | 13.923 | 0 | vs 028bf61e stock: -3.5 (+4/-11, 0.12) / -2.4 (+1/-7, 0.070) |

**Layer 0 kept soft.** Every static-group circuit, trained or not, lost window `wikitext103:128` to one token at
layer 0. `normfree/scripts/nonfinite_windows.py` traced it. That token's gated product sits 31 times above the top of
the static band, which is 16 times the median variance. No other group norm left its band by more than 4.4 times.
On run A, the overflow then pushes layer 11's degree-127 SiLU out of its domain. On 028bf61e it takes layer 32's norm
to inf. `seq_calibrate`'s `keep_soft:0` keeps that one norm soft, at the cost of 2 bootstraps. Run A's diag ppl went
from 15.10 to 14.85 (soft P3 14.47), and 028bf61e's from 15.91 to 15.41. The training made the difference on the
judged windows. The trained weights are finite on all 64, and 028bf61e still loses one. Training did not buy
accuracy. 028bf61e's zero-shot GSM8K and ARC-C are within one item flip of run A's.

**Run A2 regressed.** More steps and a stronger anchor did not keep the 0/64. Two windows go non-finite, GSM8K falls
2 points below run A, and stock GSM8K falls to 88.0. So run A's 0/64 is one checkpoint's result, not a property that
training reliably reaches. The best candidate is run A with layer 0 soft.

**One checkpoint, both modes.** Under stock ops run A trails 028bf61e by 1.5 and 1.6 points, which is not
significant (p 0.58 and 0.29), and its ppl rises 13.68 to 13.78. The weights load in stock `NemotronHForCausalLM`
unchanged. A static norm keeps `norm.weight` and stores `c` only in the circuit JSON.

## Cheddar

GO for one check before any 8x run. It is one Mamba layer of run A's layer-0-soft circuit (`normfree/eval/group_ks0/
calib_candidate/fhe_circuit_config_static.json`) on 1x H100 against the P3 layer. It needs no new kernel, because the
group norm becomes a plaintext scale on out_proj's diagonals. It must measure the two things the model above assumes.

- Removing the gated refresh leaves y·z enough levels for out_proj and the next block's norm.
- The SSM state lasts 6 tokens per refresh.

NO-GO for an 8x receipt, or for replacing 028bf61e, while the circuit loses about 3 points on GSM8K and ARC-C.
Static pre-norms are NO-GO in any form tried here.

## What this does not show

- One seed. The accuracy deltas against 028bf61e's P3 are not significant (p 0.064 to 0.42). Only the deltas against
  stock ops are (p 0.003 to 0.016).
- 300 steps per run, 600 for the group norms in two runs. Run A2 did not improve on run A, so longer training at
  these settings is not the lever. Run B's non-finite share was still falling at step 300. Baseten training, which
  would have paid for longer runs, was not available.
- Finiteness on 64 windows is a narrow test. Run A is finite on all of them, and run A2 and 028bf61e are not. A rare
  group-norm outlier decides it, so a different window set may give a different count.
- Training used the P1 circuit (activations and attention exact) and was judged under P3. The P3 ablation found
  those two families cost almost nothing on 028bf61e. That was not rechecked for static group norms.
- The latency figures are modeled from one receipt, not measured.

## Cost and reproduction

$10.31 on Modal over 13 jobs, by client wall time at list price (`gate/modal_ledger.jsonl`, names `ws2-normfree/*`).
The training runs cost $2.41, $2.47 and $2.52. The sweep and isolation diags cost $0.71. The judged evals, the window
trace and the layer-0 calibration cost $2.18, and the CPU test runs $0.03. Baseten and Daytona cost $0. `modal app
list` shows every app stopped. Checkpoints stay on the `fhe-ws2-gate` volume under `/mnt/fhe/runs/ws2-normfree/`. HF
still points at 028bf61e.

	modal run competition/fhe_nemotron/modal_runner.py --gpu H200 --name ws2-normfree/sweep \
	  --cmd "bash competition/fhe_nemotron/results/final/normfree/scripts/sweep.sh"
	modal run ... --gpu H200 --name ws2-normfree/train-group --cmd "bash -c 'TARGET=group RMS_WEIGHT=0.05 STEPS=300 \
	  SAVE_EVERY=150 bash .../train.sh && TARGET=group CKPT=\$FHE_RUN_DIR/checkpoint bash .../calib.sh'"
	modal run ... --gpu H200 --name ws2-normfree/calib-ks0 --cmd "bash -c 'export NO_P3=1 \
	  STATIC=static:group,keep_soft:0; CKPT=/mnt/fhe/runs/ws2-normfree/train-group/checkpoint OUT=candidate bash .../calib.sh'"
	modal run ... --gpu 'H100!' --name ws2-normfree/judge-group-ks0 --cmd "env TAG=ks0 NO_STOCK=1 CKPT=... \
	  STATIC_CFG=... LOCKED_CFG=... bash .../judge.sh"
	python competition/fhe_nemotron/results/final/normfree/scripts/summarize.py   # writes normfree_results.json
