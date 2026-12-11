# Shared by the norm-free scripts: the P3 circuit recipe of results/final/p3 (P2's soft norms and degree-127
# activations, staged sq_poly attention) and the locked checkpoint 028bf61e.
source competition/fhe_nemotron/results/full/scripts/common.sh
export FHE_FUSED_CHEBYSHEV=1
P3="$P1_NORMS,act:lsq,relu2_margin:3,relu2_deg:127,silu_deg:127"
P3="$P3,attn:sq_poly,attn_kernel:exp,attn_deg:7,attn_sq:5,attn_norm:staged,attn_inv_deg:31,attn_newton:2"
LOCKED_MODEL=mbdalpha/nemotron-3-nano-4b-fhe
LOCKED_REV=028bf61efe95ac2543b7d01eaa7e7c9d4381da48
# 028bf61e's weights on the volume (HF @028bf61e reproduces it item for item)
LOCKED_CKPT=/mnt/fhe/runs/full-p1/checkpoint
