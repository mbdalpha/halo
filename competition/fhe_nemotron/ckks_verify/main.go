package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"strings"
	"time"
)

// VerificationReport aggregates receipts across one or more verified blocks plus
// the 128-bit security audit and full N=65,536 RX 5700 XT k*=3 subring budget.
type VerificationReport struct {
	Verifier            string              `json:"verifier"`
	LattigoVersion      string              `json:"lattigo_version"`
	GeneratedAtUTC      string              `json:"generated_at_utc"`
	Profile             string              `json:"profile"`
	AllPassed           bool                `json:"all_passed"`
	MaxAbsErrorOverall  float64             `json:"max_abs_error_overall"`
	TotalWallTimeS      float64             `json:"total_wall_time_s"`
	Blocks              []*BlockReceipt     `json:"blocks"`
	RadeonSubringBudget RadeonSubringBudget `json:"radeon_subring_budget"`
}

func main() {
	var (
		fixturesFlag     = flag.String("fixtures", "", "Comma-separated list of block fixture JSON paths to verify")
		profileFlag      = flag.String("profile", string(ProfileFast15), "128-bit CKKS profile: fast14, fast15, full16, boot15, boot16")
		tolFlag          = flag.Float64("tol", 1e-4, "Maximum allowed absolute error vs PyTorch reference")
		outFlag          = flag.String("out", "", "Optional path to write structured JSON receipts")
		totalLevelsFlag  = flag.Int("total-42layer-levels", 612, "Total 42-layer CKKS levels for RX 5700 XT budget report")
		usableLevelsFlag = flag.Int("usable-levels-per-refresh", 11, "Usable CKKS levels per refresh at N=65,536")
		dumpParamsFlag   = flag.Bool("dump-params", false, "Print all 128-bit CKKS security specs + RX 5700 XT budget as JSON and exit")
	)
	flag.Parse()

	if *dumpParamsFlag {
		specs := make([]SecuritySpec, 0, 5)
		for _, p := range []ProfileName{ProfileFast14, ProfileFast15, ProfileFull16, ProfileBoot15, ProfileBoot16} {
			_, spec, err := NewParametersForProfile(p)
			if err != nil {
				fmt.Fprintf(os.Stderr, "error building %s: %v\n", p, err)
				os.Exit(1)
			}
			specs = append(specs, spec)
		}
		payload := map[string]any{
			"lattigo_version":       "v6.2.0",
			"security_profiles":     specs,
			"radeon_subring_budget": DefaultRadeonSubringBudget(*totalLevelsFlag, *usableLevelsFlag),
		}
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(payload)
		return
	}

	if strings.TrimSpace(*fixturesFlag) == "" {
		fmt.Fprintln(os.Stderr, "error: --fixtures is required (or pass --dump-params)")
		flag.Usage()
		os.Exit(2)
	}

	profile := ProfileName(strings.TrimSpace(*profileFlag))
	paths := strings.Split(*fixturesFlag, ",")
	started := time.Now()

	report := VerificationReport{
		Verifier:            "ckks_verify (White Circle Halo ft-nemotron WS5)",
		LattigoVersion:      "github.com/tuneinsight/lattigo/v6 v6.2.0",
		GeneratedAtUTC:      time.Now().UTC().Format(time.RFC3339),
		Profile:             string(profile),
		AllPassed:           true,
		Blocks:              make([]*BlockReceipt, 0, len(paths)),
		RadeonSubringBudget: DefaultRadeonSubringBudget(*totalLevelsFlag, *usableLevelsFlag),
	}

	for _, rawPath := range paths {
		path := strings.TrimSpace(rawPath)
		if path == "" {
			continue
		}
		fixture, err := LoadBlockFixture(path)
		if err != nil {
			fmt.Fprintf(os.Stderr, "error loading %s: %v\n", path, err)
			os.Exit(1)
		}
		receipt, err := VerifyFixture(fixture, profile, *tolFlag)
		if err != nil {
			fmt.Fprintf(os.Stderr, "error verifying %s (%s): %v\n", fixture.BlockName, fixture.BlockType, err)
			os.Exit(1)
		}
		report.Blocks = append(report.Blocks, receipt)
		if receipt.MaxAbsError > report.MaxAbsErrorOverall {
			report.MaxAbsErrorOverall = receipt.MaxAbsError
		}
		if receipt.StateMaxAbsError > report.MaxAbsErrorOverall {
			report.MaxAbsErrorOverall = receipt.StateMaxAbsError
		}
		if !receipt.Passed {
			report.AllPassed = false
		}
		fmt.Fprintf(
			os.Stderr,
			"[%s] type=%-9s mode=%-16s profile=%-6s sec=%dbit N=%d levels=%2d refreshes=%d max_abs=%.3e rmse=%.3e wall=%.2fs pass=%v\n",
			receipt.BlockName,
			receipt.BlockType,
			receipt.Mode,
			receipt.Profile,
			receipt.SecurityBits,
			receipt.RingDegree,
			receipt.LevelsConsumed,
			receipt.Refreshes,
			receipt.MaxAbsError,
			receipt.RMSE,
			receipt.WallTimeS,
			receipt.Passed,
		)
	}
	report.TotalWallTimeS = time.Since(started).Seconds()

	outBytes, err := json.MarshalIndent(report, "", "  ")
	if err != nil {
		fmt.Fprintf(os.Stderr, "marshal report: %v\n", err)
		os.Exit(1)
	}
	outBytes = append(outBytes, '\n')

	if *outFlag != "" {
		if err := os.WriteFile(*outFlag, outBytes, 0o644); err != nil {
			fmt.Fprintf(os.Stderr, "write report %s: %v\n", *outFlag, err)
			os.Exit(1)
		}
	} else {
		_, _ = os.Stdout.Write(outBytes)
	}

	if !report.AllPassed {
		os.Exit(1)
	}
}
