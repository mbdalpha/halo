// Command ckks_verify evaluates exported polynomial Nemotron-H blocks on CKKS ciphertexts
// (Lattigo v6, leveled, 128-bit parameters), decrypts the outputs and compares them with
// the PyTorch expected outputs stored in each fixture.
package main

import (
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"
	"time"
)

// VerificationReport collects the receipts of one run.
type VerificationReport struct {
	Verifier       string          `json:"verifier"`
	LattigoVersion string          `json:"lattigo_version"`
	GoVersion      string          `json:"go_version"`
	GeneratedAtUTC string          `json:"generated_at_utc"`
	Profile        string          `json:"profile"`
	Workers        int             `json:"workers"`
	NumCPU         int             `json:"num_cpu"`
	AllPassed      bool            `json:"all_passed"`
	TotalWallTimeS float64         `json:"total_wall_time_s"`
	MaxRSSBytes    int64           `json:"max_rss_bytes"`
	Blocks         []*BlockReceipt `json:"blocks"`
}

func writeFloat64s(path string, vals []float64) error {
	buf := make([]byte, 8*len(vals))
	for i, v := range vals {
		binary.LittleEndian.PutUint64(buf[i*8:], math.Float64bits(v))
	}
	return os.WriteFile(path, buf, 0o644)
}

func run() error {
	fixtures := flag.String("fixtures", "", "comma-separated block fixture JSON paths")
	profile := flag.String("profile", string(ProfileFull16), "CKKS profile: fast14, fast15 or full16")
	tol := flag.Float64("tol", 1e-4, "max absolute error allowed against the fixture's expected output")
	out := flag.String("out", "", "write the JSON report here instead of stdout")
	decryptedDir := flag.String("decrypted-dir", "", "write each block's decrypted output (float64 LE) here")
	workers := flag.Int("workers", runtime.NumCPU(), "parallel workers for matvec, recurrence and score loops")
	flag.Parse()
	if strings.TrimSpace(*fixtures) == "" {
		flag.Usage()
		return fmt.Errorf("--fixtures is required")
	}

	started := time.Now()
	report := VerificationReport{
		Verifier:       "competition/fhe_nemotron/ckks_verify",
		LattigoVersion: "github.com/tuneinsight/lattigo/v6 v6.2.0",
		GoVersion:      runtime.Version(),
		GeneratedAtUTC: started.UTC().Format(time.RFC3339),
		Profile:        *profile,
		Workers:        *workers,
		NumCPU:         runtime.NumCPU(),
		AllPassed:      true,
	}
	for _, path := range strings.Split(*fixtures, ",") {
		path = strings.TrimSpace(path)
		if path == "" {
			continue
		}
		f, err := LoadBlockFixture(path)
		if err != nil {
			return err
		}
		rec, err := VerifyFixture(f, ProfileName(*profile), *tol, *workers)
		if err != nil {
			return fmt.Errorf("verify %s (%s): %w", f.BlockName, f.BlockType, err)
		}
		f.rawBin = nil
		report.Blocks = append(report.Blocks, rec)
		report.AllPassed = report.AllPassed && rec.Passed
		if *decryptedDir != "" {
			if err := writeFloat64s(filepath.Join(*decryptedDir, f.BlockName+".output.f64"), rec.Observed); err != nil {
				return err
			}
			if rec.ObservedState != nil {
				if err := writeFloat64s(filepath.Join(*decryptedDir, f.BlockName+".ssm_state.f64"), rec.ObservedState); err != nil {
					return err
				}
			}
		}
		fmt.Fprintf(os.Stderr, "[%s] %s N=%d levels=%d/%d keys=%d max_abs=%.3e rel_l2=%.3e eval=%.1fs wall=%.1fs pass=%v\n",
			rec.BlockName, rec.Mode, rec.RingDegree, rec.LevelsConsumed, rec.MaxLevel, rec.GaloisKeys,
			rec.MaxAbsError, rec.RelativeL2Error, rec.EvalTimeS, rec.WallTimeS, rec.Passed)
		runtime.GC()
	}
	report.TotalWallTimeS = time.Since(started).Seconds()
	var ru syscall.Rusage
	if err := syscall.Getrusage(syscall.RUSAGE_SELF, &ru); err == nil {
		report.MaxRSSBytes = ru.Maxrss * 1024
	}

	data, err := json.MarshalIndent(report, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	if *out != "" {
		return os.WriteFile(*out, data, 0o644)
	}
	_, err = os.Stdout.Write(data)
	return err
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}
