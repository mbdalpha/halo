// Command ckks_verify evaluates exported polynomial Nemotron-H blocks on CKKS ciphertexts
// (Lattigo v6, 128-bit parameters, leveled or with bootstrapping), decrypts the outputs and
// compares them with the PyTorch expected outputs stored in each fixture.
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
	Blocks         []*BlockReceipt `json:"blocks,omitempty"`
	Stack          *StackReceipt   `json:"stack,omitempty"`
}

func writeFloat64s(path string, vals []float64) error {
	buf := make([]byte, 8*len(vals))
	for i, v := range vals {
		binary.LittleEndian.PutUint64(buf[i*8:], math.Float64bits(v))
	}
	return os.WriteFile(path, buf, 0o644)
}

func writeDecrypted(dir, name string, output, state []float64) error {
	if dir == "" {
		return nil
	}
	if err := writeFloat64s(filepath.Join(dir, name+".output.f64"), output); err != nil {
		return err
	}
	if state == nil {
		return nil
	}
	return writeFloat64s(filepath.Join(dir, name+".ssm_state.f64"), state)
}

func run() error {
	fixtures := flag.String("fixtures", "", "comma-separated block fixture JSON paths")
	profile := flag.String("profile", string(ProfileFull16), "CKKS profile: fast14, fast15, full16 or boot16 (bootstrapping)")
	tol := flag.Float64("tol", 1e-4, "max absolute error allowed against the fixture's expected output")
	out := flag.String("out", "", "write the JSON report here instead of stdout")
	decryptedDir := flag.String("decrypted-dir", "", "write each block's decrypted output (float64 LE) here")
	workers := flag.Int("workers", runtime.NumCPU(), "parallel workers for matvec, recurrence and score loops")
	stack := flag.Bool("stack", false, "chain the fixtures in order on one encrypted token instead of checking each block alone")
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
	var loaded []*BlockFixture
	for _, path := range strings.Split(*fixtures, ",") {
		if path = strings.TrimSpace(path); path == "" {
			continue
		}
		f, err := LoadBlockFixture(path)
		if err != nil {
			return err
		}
		loaded = append(loaded, f)
	}
	if *stack {
		rec, err := VerifyStack(loaded, ProfileName(*profile), *tol, *workers)
		if err != nil {
			return err
		}
		report.Stack = rec
		report.AllPassed = rec.Passed
		for _, layer := range rec.Layers {
			if err := writeDecrypted(*decryptedDir, "stack_"+layer.BlockName, layer.Observed, layer.ObservedState); err != nil {
				return err
			}
			fmt.Fprintf(os.Stderr, "[stack] %s max_abs=%.3e rel_l2=%.3e state_max_abs=%.3e\n",
				layer.BlockName, layer.MaxAbsError, layer.RelativeL2Error, layer.StateMaxAbsError)
		}
	}
	for _, f := range loaded {
		if *stack {
			break
		}
		rec, err := VerifyFixture(f, ProfileName(*profile), *tol, *workers)
		if err != nil {
			return fmt.Errorf("verify %s (%s): %w", f.BlockName, f.BlockType, err)
		}
		f.rawBin = nil
		report.Blocks = append(report.Blocks, rec)
		report.AllPassed = report.AllPassed && rec.Passed
		if err := writeDecrypted(*decryptedDir, f.BlockName, rec.Observed, rec.ObservedState); err != nil {
			return err
		}
		fmt.Fprintf(os.Stderr, "[%s] %s N=%d levels=%d/%d keys=%d bootstraps=%d max_abs=%.3e rel_l2=%.3e eval=%.1fs wall=%.1fs pass=%v\n",
			rec.BlockName, rec.Mode, rec.RingDegree, rec.LevelsConsumed, rec.MaxLevel, rec.GaloisKeys, rec.Bootstraps,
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
