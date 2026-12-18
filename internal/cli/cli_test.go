package cli

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ErenA001/gonb-spam-filter/internal/dataset"
)

const sampleCSV = "../../data/sample.csv"

// run executes the CLI and returns exit code, stdout and stderr.
func run(t *testing.T, stdin string, args ...string) (int, string, string) {
	t.Helper()
	var out, errBuf bytes.Buffer
	code := Run(args, strings.NewReader(stdin), &out, &errBuf)
	return code, out.String(), errBuf.String()
}

// trainSample trains on the bundled sample data and returns the model path.
func trainSample(t *testing.T) string {
	t.Helper()
	modelPath := filepath.Join(t.TempDir(), "model.json")
	code, out, errOut := run(t, "", "train", "--data", sampleCSV, "--model", modelPath)
	if code != ExitOK {
		t.Fatalf("train exit code = %d, stderr = %q", code, errOut)
	}
	if !strings.Contains(out, "trained on") {
		t.Fatalf("train output = %q, want a summary", out)
	}
	return modelPath
}

func TestSampleDatasetIsUsable(t *testing.T) {
	records, err := dataset.LoadCSVFile(sampleCSV)
	if err != nil {
		t.Fatalf("LoadCSVFile() error = %v", err)
	}
	if len(records) < 40 {
		t.Errorf("sample has %d records, want at least 40", len(records))
	}
	counts := map[string]int{}
	for _, r := range records {
		counts[r.Label]++
	}
	if counts["spam"] == 0 || counts["ham"] == 0 || len(counts) != 2 {
		t.Errorf("label counts = %v, want exactly spam and ham", counts)
	}
}

func TestTrainPredictExplainWorkflow(t *testing.T) {
	modelPath := trainSample(t)

	tests := []struct {
		name string
		text string
		want string
	}{
		{"english spam", "Congratulations! Click now to claim your free prize", "prediction: spam"},
		{"turkish spam", "Tebrikler, ücretsiz hediye kazandınız, hemen tıklayın", "prediction: spam"},
		{"turkish ham", "Toplantı yarın öğle yemeği için buluşalım", "prediction: ham"},
		{"english ham", "Could you send me the slides from the lecture?", "prediction: ham"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			code, out, errOut := run(t, "", "predict", "--model", modelPath, tc.text)
			if code != ExitOK {
				t.Fatalf("exit code = %d, stderr = %q", code, errOut)
			}
			if !strings.Contains(out, tc.want) {
				t.Errorf("output = %q, want it to contain %q", out, tc.want)
			}
		})
	}

	t.Run("stdin", func(t *testing.T) {
		code, out, errOut := run(t, "Win a free prize now, click to claim", "predict", "--model", modelPath)
		if code != ExitOK {
			t.Fatalf("exit code = %d, stderr = %q", code, errOut)
		}
		if !strings.Contains(out, "prediction: spam") {
			t.Errorf("output = %q, want spam prediction", out)
		}
	})

	t.Run("explain", func(t *testing.T) {
		code, out, errOut := run(t, "", "explain", "--model", modelPath, "--top", "3")
		if code != ExitOK {
			t.Fatalf("exit code = %d, stderr = %q", code, errOut)
		}
		for _, want := range []string{"== spam ==", "== ham =="} {
			if !strings.Contains(out, want) {
				t.Errorf("explain output is missing %q:\n%s", want, out)
			}
		}
	})
}

func TestEvalIsReproducible(t *testing.T) {
	args := []string{"eval", "--data", sampleCSV, "--seed", "7"}
	code1, out1, errOut := run(t, "", args...)
	if code1 != ExitOK {
		t.Fatalf("exit code = %d, stderr = %q", code1, errOut)
	}
	for _, want := range []string{"Accuracy", "Precision", "Confusion matrix"} {
		if !strings.Contains(out1, want) {
			t.Errorf("eval output is missing %q:\n%s", want, out1)
		}
	}
	code2, out2, _ := run(t, "", args...)
	if code2 != ExitOK || out1 != out2 {
		t.Errorf("same seed produced different output:\n%s\n---\n%s", out1, out2)
	}
}

func TestExitCodes(t *testing.T) {
	missingModel := filepath.Join(t.TempDir(), "missing.json")
	corruptModel := filepath.Join(t.TempDir(), "corrupt.json")
	if err := os.WriteFile(corruptModel, []byte("{broken"), 0o644); err != nil {
		t.Fatal(err)
	}

	tests := []struct {
		name  string
		stdin string
		args  []string
		want  int
	}{
		{"no arguments", "", nil, ExitUsage},
		{"unknown command", "", []string{"bogus"}, ExitUsage},
		{"help", "", []string{"help"}, ExitOK},
		{"train without data flag", "", []string{"train"}, ExitUsage},
		{"train unknown flag", "", []string{"train", "--nope"}, ExitUsage},
		{"train help flag", "", []string{"train", "-h"}, ExitOK},
		{"train missing data file", "", []string{"train", "--data", "absent.csv", "--model", missingModel}, ExitError},
		{"train extra arguments", "", []string{"train", "--data", sampleCSV, "extra"}, ExitUsage},
		{"predict without text", "   ", []string{"predict", "--model", missingModel}, ExitUsage},
		{"predict missing model", "", []string{"predict", "--model", missingModel, "hello"}, ExitError},
		{"predict corrupt model", "", []string{"predict", "--model", corruptModel, "hello"}, ExitError},
		{"explain corrupt model", "", []string{"explain", "--model", corruptModel}, ExitError},
		{"eval invalid ratio", "", []string{"eval", "--data", sampleCSV, "--test-ratio", "2"}, ExitError},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			code, _, _ := run(t, tc.stdin, tc.args...)
			if code != tc.want {
				t.Errorf("Run(%v) exit code = %d, want %d", tc.args, code, tc.want)
			}
		})
	}
}

func TestCorruptModelReportsOnStderr(t *testing.T) {
	corrupt := filepath.Join(t.TempDir(), "corrupt.json")
	if err := os.WriteFile(corrupt, []byte("{broken"), 0o644); err != nil {
		t.Fatal(err)
	}
	_, out, errOut := run(t, "", "predict", "--model", corrupt, "hello")
	if out != "" {
		t.Errorf("stdout = %q, want empty on failure", out)
	}
	if !strings.Contains(errOut, "gonb predict") {
		t.Errorf("stderr = %q, want it to mention the failing command", errOut)
	}
}
