package main

import (
	"fmt"
	"math"

	"github.com/tuneinsight/lattigo/v6/circuits/ckks/bootstrapping"
	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

// ProfileName identifies a 128-bit CKKS parameter set.
type ProfileName string

const (
	// ProfileFast14 is LogN=14 (8,192 slots), 11 levels, LogQP 436 <= 438.
	ProfileFast14 ProfileName = "fast14"
	// ProfileFast15 is LogN=15 (16,384 slots), 22 levels, LogQP 878 <= 881.
	ProfileFast15 ProfileName = "fast15"
	// ProfileFull16 is LogN=16 (32,768 slots), 28 levels at scale 2^45, LogQP 1540 <= 1747.
	ProfileFull16 ProfileName = "full16"
	// ProfileBoot16 is LogN=16 with bootstrapping: Lattigo's dense-secret N16QP1767H32768H32 set with
	// one residual prime removed so the bootstrapping modulus stays under the 128-bit bound.
	// 12 residual levels at scale 2^40.
	ProfileBoot16 ProfileName = "boot16"
)

const logN16Bound128, logN16BoundSource = 1747.0, "OpenFHE HEStd_128_classic table for ring dimension 65536, uniform ternary secret"

// SecuritySpec records the RLWE parameters of a profile and the LogQP bound it is held to.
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
	BoundSource        string  `json:"max_128bit_log_qp_source"`
	SecretDistribution string  `json:"secret_distribution"`
	ErrorSigma         float64 `json:"error_sigma"`
	Bootstrapping      bool    `json:"bootstrapping"`
	// Set for ProfileBoot16: the bootstrapping circuit's own modulus, which bounds the security.
	BootLogQP             float64 `json:"boot_log_qp,omitempty"`
	BootDepth             int     `json:"boot_depth,omitempty"`
	EphemeralSecretWeight int     `json:"ephemeral_secret_hamming_weight,omitempty"`
	BootLogMessageRatio   int     `json:"boot_log_message_ratio,omitempty"`
}

func chainLogQ(first, rest, levels int) []int {
	logQ := make([]int, levels+1)
	logQ[0] = first
	for i := 1; i <= levels; i++ {
		logQ[i] = rest
	}
	return logQ
}

// NewParametersForProfile builds the Lattigo parameters of a profile and refuses any
// set whose LogQP exceeds the 128-bit bound for uniform ternary secrets at that ring degree.
func NewParametersForProfile(profile ProfileName) (ckks.Parameters, SecuritySpec, error) {
	var lit ckks.ParametersLiteral
	var bound float64
	var source string
	switch profile {
	case ProfileFast14:
		lit = ckks.ParametersLiteral{LogN: 14, LogQ: chainLogQ(40, 28, 11), LogP: []int{44, 44}, LogDefaultScale: 28}
		bound, source = 438, "HE Standard (2018) Table 1, 128-bit classical, ternary secret"
	case ProfileFast15:
		lit = ckks.ParametersLiteral{LogN: 15, LogQ: chainLogQ(46, 31, 22), LogP: []int{50, 50, 50}, LogDefaultScale: 31}
		bound, source = 881, "HE Standard (2018) Table 1, 128-bit classical, ternary secret"
	case ProfileFull16:
		lit = ckks.ParametersLiteral{LogN: 16, LogQ: chainLogQ(60, 45, 28), LogP: []int{55, 55, 55, 55}, LogDefaultScale: 45}
		bound, source = logN16Bound128, logN16BoundSource
	case ProfileBoot16:
		lit = bootstrapping.N16QP1767H32768H32.SchemeParams
		lit.LogQ = chainLogQ(60, 40, 12)
		bound, source = logN16Bound128, logN16BoundSource
	default:
		return ckks.Parameters{}, SecuritySpec{}, fmt.Errorf("unknown CKKS profile %q (choose fast14, fast15, full16 or boot16)", profile)
	}
	lit.RingType = ring.Standard
	lit.Xs = rlwe.DefaultXs
	lit.Xe = rlwe.DefaultXe

	params, err := ckks.NewParametersFromLiteral(lit)
	if err != nil {
		return ckks.Parameters{}, SecuritySpec{}, fmt.Errorf("build CKKS params for %s: %w", profile, err)
	}
	logQP := params.LogQP()
	if logQP > bound {
		return ckks.Parameters{}, SecuritySpec{}, fmt.Errorf("profile %s: LogQP=%.2f exceeds the 128-bit bound %.0f", profile, logQP, bound)
	}
	sigma := 0.0
	if g, ok := params.Xe().(ring.DiscreteGaussian); ok {
		sigma = g.Sigma
	}
	return params, SecuritySpec{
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
		Max128BitLogQP:     bound,
		BoundSource:        source,
		SecretDistribution: fmt.Sprintf("%T%+v", params.Xs(), params.Xs()),
		ErrorSigma:         sigma,
		Bootstrapping:      profile == ProfileBoot16,
	}, nil
}

// NewBootstrappingParameters returns the bootstrapping parameters of ProfileBoot16 for ciphertexts
// with 2^logSlots slots, refusing any set whose bootstrapping modulus exceeds the 128-bit bound.
func NewBootstrappingParameters(params ckks.Parameters, spec *SecuritySpec, logSlots int) (bootstrapping.Parameters, error) {
	lit := bootstrapping.N16QP1767H32768H32.BootstrappingParams
	lit.LogSlots = &logSlots
	btp, err := bootstrapping.NewParametersFromLiteral(params, lit)
	if err != nil {
		return bootstrapping.Parameters{}, fmt.Errorf("build bootstrapping params: %w", err)
	}
	logQP := btp.BootstrappingParameters.LogQP()
	if logQP > spec.Max128BitLogQP {
		return bootstrapping.Parameters{}, fmt.Errorf("bootstrapping LogQP=%.2f exceeds the 128-bit bound %.0f", logQP, spec.Max128BitLogQP)
	}
	spec.BootLogQP = math.Round(logQP*100) / 100
	spec.BootDepth = btp.BootstrappingParameters.MaxLevel() - params.MaxLevel()
	spec.EphemeralSecretWeight = btp.EphemeralSecretWeight
	spec.BootLogMessageRatio = btp.Mod1ParametersLiteral.LogMessageRatio
	return btp, nil
}
