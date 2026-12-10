# Shared by the full-run scripts: WS3's corpus at its pinned revision and the P1 circuit design (gate v2's P1c recipe,
# with the 16x group-norm margin from the start).
CORPUS=mbdalpha/nemotron-4b-fhe-distill@b55c8ee8b92937ddf5533fd90e77efc7f3699095
G=competition/fhe_nemotron
NORMS=norm:soft,norm_margin:3,group_margin:15
P1_NORMS=$NORMS,norm_deg:15,norm_newton:1
P1=$P1_NORMS,exact:attn+mlp+mamba_silu
# Training: alpha 1 from step 0 with no clamps (exactly as judged), half the micro-batches anchored to stock ops.
# 64 calib rows: 128 next to the optimizer state ran an H200 out of memory at the first recalibration.
TRAIN_FLAGS="--corpus $CORPUS --calibrate $P1 --calib-rows 64 --grad-accum 16 --max-length 1024 --lr 1.5e-5
  --anchor-every 2 --homotopy-frac 0 --var-weight 0.2 --recalibrate-at 0.25 0.5 0.75 --max-auto-recalibrations 8"
