set -e
R=$FHE_RUN_DIR
python competition/fhe_nemotron/profile_activations.py --num-samples 256 --skip-positions 5 --out $R/activation_telemetry.json > /dev/null
for c in 0.5 0.01 0; do
  python competition/fhe_nemotron/calibrate_ckks.py $R/activation_telemetry.json --out-dir $R/configs --coverage $c --suffix _p5_cov$c
done
C=$R/configs
python competition/fhe_nemotron/gate_eval.py --out $R/report.json --base --score-from 5 --ppl-windows 16 --arc-n 0 --gsm8k-n 0 \
  --circuit m05=$C/fhe_circuit_config_medium_p5_cov0.5.json \
  --circuit m001=$C/fhe_circuit_config_medium_p5_cov0.01.json \
  --circuit m0=$C/fhe_circuit_config_medium_p5_cov0.json \
  --ablation m05 m001 m0
