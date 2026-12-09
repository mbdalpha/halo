set -e
R=$FHE_RUN_DIR; T=/mnt/fhe/runs/diag-v2-prefix5/activation_telemetry.json
python competition/fhe_nemotron/calibrate_ckks.py $T --out-dir $R --presets medium relaxed --coverage 0.01 --norm-coverage 0 --suffix _p5
python competition/fhe_nemotron/calibrate_ckks.py $T --out-dir $R --presets medium --coverage 0.01 --norm-coverage 0 --mamba-decay-mode static --suffix _p5_static
python competition/fhe_nemotron/gate_eval.py --out $R/report.json --score-from 5 --ppl-windows 16 --arc-n 0 --gsm8k-n 0 \
  --circuit med=$R/fhe_circuit_config_medium_p5.json --circuit rel=$R/fhe_circuit_config_relaxed_p5.json \
  --circuit medstatic=$R/fhe_circuit_config_medium_p5_static.json --ablation med rel medstatic \
  --ablation-steps norm mamba_norm mamba_decay mlp mamba_silu norms+decay norms+decay+mlp norms+decay+silu all_but_attn
