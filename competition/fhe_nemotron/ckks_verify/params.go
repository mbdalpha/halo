package main

import (
	"fmt"
	"math"

	"github.com/tuneinsight/lattigo/v6/circuits/ckks/bootstrapping"
	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils"
)

// ProfileName identifies a standardized 128-bit CKKS cryptographic parameter set.
type ProfileName string

const (
	// ProfileFast14 is a 128-bit secure LogN=14 (N=16,384, 8,192 slots) profile
	// with LogQP <= 438 bits (Homomorphic Encryption Standard classical 128-bit bound
	// for uniform ternary secrets) supporting up to 11 multiplicative levels (MLP & micro-ops).
	ProfileFast14 ProfileName = "fast14"

	// ProfileFast15 is a 128-bit secure LogN=15 (N=32,768, 16,384 slots) profile
	// with LogQP <= 880 bits (HES classical 128-bit bound for uniform ternary secrets;
	// cf. Lattigo N15QP880H16384H32) supporting 22 multiplicative levels for instant
	// CPU verification of MLP, Attention, and Mamba-2 blocks.
	ProfileFast15 ProfileName = "fast15"

	// ProfileFull16 is the production 128-bit secure LogN=16 (N=65,536, 32,768 slots)
	// profile matching NVIDIA-Nemotron-3-Nano-4B slot geometry (hidden_size=3136 padded
	// to 4096, MLP intermediate=12544 padded to 16384, Mamba conv_dim=9728 padded to 16384)
	// with LogDefaultScale=45, 28 multiplicative levels, and LogQP <= 1540 bits
	// (128-bit secure even for sparse H=192, +230b margin for dense ternary DefaultXs).
	ProfileFull16 ProfileName = "full16"

	// ProfileBoot15 is a 128-bit secure LogN=15 profile paired with real Lattigo CKKS
	// bootstrapping (derived from bootstrapping.N15QP768H192H32, 11 usable levels per
	// refresh, H=192 main / H=32 ephemeral secret) for mid-block ciphertext refreshing.
	ProfileBoot15 ProfileName = "boot15"

	// ProfileBoot16 is the full N=65,536 (LogN=16) 128-bit secure bootstrapping profile
	// aligned with the RX 5700 XT k*=3 subring-collapsed ModUp engine (11 usable levels
	// per refresh, 32,768 slots).
	ProfileBoot16 ProfileName = "boot16"
)

// SecuritySpec documents the exact RLWE parameters and verified 128-bit security margin.
type SecuritySpec struct {
	Profile            string  `json:"profile"`
	SecurityBits       int     `json:"security_bits"`
	LogN               int     `json:"log_n"`
	RingDegree         int     `json:"ring_degree"`
	MaxSlots           int     `json:"max_slots"`
	MaxLevel           int     `json:"max_level"`
	LogDefaultScale    int     `json:"log_default_scale"`
	LogQ               float64 `json:"log_q"`
	LogP               float64 `json:"log_p"`
	LogQP              float64 `json:"log_qp"`
	Max128BitLogQP     float64 `json:"max_128bit_log_qp"`
	SecretDistribution string  `json:"secret_distribution"`
	ErrorSigma         float64 `json:"error_sigma"`
	Bootstrapping      bool    `json:"bootstrapping_enabled"`
	BootstrapLogQP     float64 `json:"bootstrap_log_qp,omitempty"`
}

// RadeonSubringBudget reports the exact 42-layer Nemotron-3-Nano-4B CKKS circuit
// footprint mapped onto our verified RX 5700 XT k*=3 subring-collapsed engine.
type RadeonSubringBudget struct {
	TargetModel                string  `json:"target_model"`
	RingDegree                 int     `json:"ring_degree"`
	Slots                      int     `json:"slots"`
	HiddenPaddedSlots          int     `json:"hidden_padded_slots"`
	HiddenCopiesPerCiphertext  int     `json:"hidden_copies_per_ciphertext"`
	MLPPaddedSlots             int     `json:"mlp_intermediate_padded_slots"`
	MambaInnerPaddedSlots      int     `json:"mamba_inner_padded_slots"`
	MambaConvPaddedSlots       int     `json:"mamba_conv_padded_slots"`
	SubringStepK               int     `json:"radeon_subring_modup_k"`
	SubringEphemeralWeight     int     `json:"subring_ephemeral_hamming_weight"`
	SubringP0Bits              int     `json:"subring_p0_bits"`
	UsableLevelsPerRefresh     int     `json:"usable_levels_per_refresh"`
	WarmRefreshSecondsRX5700XT float64 `json:"warm_refresh_seconds_rx5700xt"`
	ModUpSecondsRX5700XT       float64 `json:"modup_seconds_rx5700xt"`
	ModDownMsPerConvRX5700XT   float64 `json:"moddown_ms_per_conv_rx5700xt"`
	SteadyVRAMGiBRX5700XT      float64 `json:"steady_vram_gib_rx5700xt"`
	MappedGaloisSavedMB        float64 `json:"mapped_galois_saved_mb"`
	ClientWireSavedMB          float64 `json:"client_wire_saved_mb"`
	Total42LayerLevels         int     `json:"total_42layer_levels"`
	EstimatedRefreshesPerToken int     `json:"estimated_refreshes_per_token"`
	EstWarmRefreshLatencyS     float64 `json:"estimated_warm_refresh_latency_s"`
}

// DefaultRadeonSubringBudget constructs the RX 5700 XT k*=3 budget report for a
// given 42-layer total multiplicative level count (e.g., 496 strict / 612 medium / 768 relaxed).
func DefaultRadeonSubringBudget(totalLevels, usablePerRefresh int) RadeonSubringBudget {
	if usablePerRefresh <= 0 {
		usablePerRefresh = 11
	}
	if totalLevels <= 0 {
		totalLevels = 612
	}
	refreshes := (totalLevels + usablePerRefresh - 1) / usablePerRefresh
	const warmRefreshS = 7.45 // Measured on AMD Radeon RX 5700 XT (RADEON_SUBRING_MODUP=3)
	return RadeonSubringBudget{
		TargetModel:                "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16",
		RingDegree:                 65536,
		Slots:                      32768,
		HiddenPaddedSlots:          4096,
		HiddenCopiesPerCiphertext:  8,
		MLPPaddedSlots:             16384,
		MambaInnerPaddedSlots:      8192,
		MambaConvPaddedSlots:       16384,
		SubringStepK:               3,
		SubringEphemeralWeight:     64,
		SubringP0Bits:              43,
		UsableLevelsPerRefresh:     usablePerRefresh,
		WarmRefreshSecondsRX5700XT: warmRefreshS,
		ModUpSecondsRX5700XT:       0.432,
		ModDownMsPerConvRX5700XT:   12.5,
		SteadyVRAMGiBRX5700XT:      6.760,
		MappedGaloisSavedMB:        603.98,
		ClientWireSavedMB:          302.00,
		Total42LayerLevels:         totalLevels,
		EstimatedRefreshesPerToken: refreshes,
		EstWarmRefreshLatencyS:     math.Round(float64(refreshes)*warmRefreshS*100) / 100,
	}
}

// NewParametersForProfile instantiates a verified 128-bit CKKS parameter set and
// returns both the Lattigo parameters and an audited SecuritySpec.
func NewParametersForProfile(profile ProfileName) (ckks.Parameters, SecuritySpec, error) {
	var lit ckks.ParametersLiteral
	var max128LogQP float64
	var secretDesc string
	var bootEnabled bool

	switch profile {
	case ProfileFast14:
		// 128-bit classical HES bound for N=16,384, uniform ternary Xs, sigma=3.2: LogQP <= 438.
		// LogQ = [40] + 11*[28] = 348 bits; LogP = [44, 44] = 88 bits -> LogQP = 436 <= 438.
		logQ := make([]int, 12)
		logQ[0] = 40
		for i := 1; i < len(logQ); i++ {
			logQ[i] = 28
		}
		lit = ckks.ParametersLiteral{
			LogN:            14,
			LogQ:            logQ,
			LogP:            []int{44, 44},
			LogDefaultScale: 28,
			RingType:        ring.Standard,
			Xs:              rlwe.DefaultXs,
			Xe:              rlwe.DefaultXe,
		}
		max128LogQP = 438.0
		secretDesc = "uniform_ternary_density_2_3"

	case ProfileFast15:
		// 128-bit classical HES bound for N=32,768, uniform ternary Xs, sigma=3.2: LogQP <= 881
		// (cf. Lattigo bootstrapping.N15QP880H16384H32 at 880 bits).
		// LogQ = [46] + 22*[31] = 728 bits; LogP = [50, 50, 50] = 150 bits -> LogQP = 878 <= 881.
		logQ := make([]int, 23)
		logQ[0] = 46
		for i := 1; i < len(logQ); i++ {
			logQ[i] = 31
		}
		lit = ckks.ParametersLiteral{
			LogN:            15,
			LogQ:            logQ,
			LogP:            []int{50, 50, 50},
			LogDefaultScale: 31,
			RingType:        ring.Standard,
			Xs:              rlwe.DefaultXs,
			Xe:              rlwe.DefaultXe,
		}
		max128LogQP = 881.0
		secretDesc = "uniform_ternary_density_2_3"

	case ProfileFull16:
		// 128-bit classical HES bound for N=65,536, uniform ternary Xs, sigma=3.2: LogQP <= 1770
		// (and <= 1553 even for sparse H=192, cf. Lattigo N16QP1553H192H32).
		// LogQ = [60] + 28*[45] = 1320 bits; LogP = [55, 55, 55, 55] = 220 bits -> LogQP = 1540.
		logQ := make([]int, 29)
		logQ[0] = 60
		for i := 1; i < len(logQ); i++ {
			logQ[i] = 45
		}
		lit = ckks.ParametersLiteral{
			LogN:            16,
			LogQ:            logQ,
			LogP:            []int{55, 55, 55, 55},
			LogDefaultScale: 45,
			RingType:        ring.Standard,
			Xs:              rlwe.DefaultXs,
			Xe:              rlwe.DefaultXe,
		}
		max128LogQP = 1770.0
		secretDesc = "uniform_ternary_density_2_3"

	case ProfileBoot15:
		// Derived directly from Lattigo's 128-bit N15QP768H192H32 bootstrapping preset
		// (matching our verified prior RX 5700 XT engine in normalization.go).
		p := bootstrapping.N15QP768H192H32.SchemeParams
		p.LogN = 15
		p.LogDefaultScale = 35
		p.LogQ = []int{p.LogDefaultScale + 8, 50}
		for len(p.LogQ) < 12 {
			p.LogQ = append(p.LogQ, p.LogDefaultScale)
		}
		lit = p
		max128LogQP = 768.0
		secretDesc = "ternary_sparse_H192_Heph32"
		bootEnabled = true

	case ProfileBoot16:
		// Full N=65,536 bootstrapping profile (cf. N16QP1546H192H32 & prior RX 5700 XT LogN=16).
		p := bootstrapping.N16QP1546H192H32.SchemeParams
		p.LogN = 16
		p.LogDefaultScale = 40
		p.LogQ = []int{60}
		for len(p.LogQ) < 12 {
			p.LogQ = append(p.LogQ, 40)
		}
		p.LogP = []int{61, 61, 61, 61, 61}
		lit = p
		max128LogQP = 1553.0
		secretDesc = "ternary_sparse_H192_Heph32"
		bootEnabled = true

	default:
		return ckks.Parameters{}, SecuritySpec{}, fmt.Errorf("unknown CKKS profile %q (choose fast14, fast15, full16, boot15, or boot16)", profile)
	}

	params, err := ckks.NewParametersFromLiteral(lit)
	if err != nil {
		return ckks.Parameters{}, SecuritySpec{}, fmt.Errorf("build CKKS params for %s: %w", profile, err)
	}

	logQP := params.LogQP()
	if logQP > max128LogQP+0.5 {
		return ckks.Parameters{}, SecuritySpec{}, fmt.Errorf("security violation for %s: LogQP=%.2f exceeds 128-bit bound %.2f", profile, logQP, max128LogQP)
	}

	sigma := 0.0
	if g, ok := params.Xe().(ring.DiscreteGaussian); ok {
		sigma = g.Sigma
	}

	spec := SecuritySpec{
		Profile:            string(profile),
		SecurityBits:       128,
		LogN:               params.LogN(),
		RingDegree:         params.N(),
		MaxSlots:           params.MaxSlots(),
		MaxLevel:           params.MaxLevel(),
		LogDefaultScale:    params.LogDefaultScale(),
		LogQ:               math.Round(params.LogQ()*100) / 100,
		LogP:               math.Round(params.LogP()*100) / 100,
		LogQP:              math.Round(logQP*100) / 100,
		Max128BitLogQP:     max128LogQP,
		SecretDistribution: secretDesc,
		ErrorSigma:         sigma,
		Bootstrapping:      bootEnabled,
	}
	return params, spec, nil
}

// NewBootstrapParameters builds matching Lattigo bootstrapping parameters for boot15 / boot16.
func NewBootstrapParameters(params ckks.Parameters, logSlots int) (bootstrapping.Parameters, error) {
	if params.LogN() == 15 {
		lit := bootstrapping.N15QP768H192H32.BootstrappingParams
		lit.LogN = utils.Pointy(15)
		lit.LogSlots = utils.Pointy(logSlots)
		return bootstrapping.NewParametersFromLiteral(params, lit)
	}
	if params.LogN() == 16 {
		lit := bootstrapping.N16QP1546H192H32.BootstrappingParams
		lit.LogN = utils.Pointy(16)
		lit.LogSlots = utils.Pointy(logSlots)
		return bootstrapping.NewParametersFromLiteral(params, lit)
	}
	return bootstrapping.Parameters{}, fmt.Errorf("bootstrapping only supported for LogN=15 or 16, got LogN=%d", params.LogN())
}
