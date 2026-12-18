package cli

import (
	"fmt"
	"strings"
	"testing"

	"github.com/ErenA001/gonb-spam-filter/internal/dataset"
)

func TestCVReport(t *testing.T) {
	records, err := dataset.LoadCSVFile(sampleCSV)
	if err != nil {
		t.Fatalf("LoadCSVFile() error = %v", err)
	}
	code, out, errOut := run(t, "", "cv", "--data", sampleCSV, "--folds", "4")
	if code != ExitOK {
		t.Fatalf("exit code = %d, stderr = %q", code, errOut)
	}
	wants := []string{
		"folds: 4",
		"Mean accuracy:",
		"Mean macro F1:",
		"Confusion matrix",
		// every record is tested exactly once, so the pooled matrix covers all of them
		fmt.Sprintf("(%d samples)", len(records)),
	}
	for _, want := range wants {
		if !strings.Contains(out, want) {
			t.Errorf("cv output is missing %q:\n%s", want, out)
		}
	}
}

func TestCVIsReproducible(t *testing.T) {
	args := []string{"cv", "--data", sampleCSV, "--seed", "3"}
	code1, out1, errOut := run(t, "", args...)
	if code1 != ExitOK {
		t.Fatalf("exit code = %d, stderr = %q", code1, errOut)
	}
	code2, out2, _ := run(t, "", args...)
	if code2 != ExitOK || out1 != out2 {
		t.Errorf("same seed produced different output:\n%s\n---\n%s", out1, out2)
	}
}

func TestCVExitCodes(t *testing.T) {
	tests := []struct {
		name string
		args []string
		want int
	}{
		{"missing data flag", []string{"cv"}, ExitUsage},
		{"unknown flag", []string{"cv", "--nope"}, ExitUsage},
		{"extra arguments", []string{"cv", "--data", sampleCSV, "extra"}, ExitUsage},
		{"help flag", []string{"cv", "-h"}, ExitOK},
		{"one fold", []string{"cv", "--data", sampleCSV, "--folds", "1"}, ExitError},
		{"more folds than records", []string{"cv", "--data", sampleCSV, "--folds", "1000"}, ExitError},
		{"missing data file", []string{"cv", "--data", "absent.csv"}, ExitError},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			code, _, _ := run(t, "", tc.args...)
			if code != tc.want {
				t.Errorf("Run(%v) exit code = %d, want %d", tc.args, code, tc.want)
			}
		})
	}
}
