// Package cli implements the gonb command line: train, predict, eval, cv, explain.
//
// Run takes explicit streams instead of touching os.Stdin/os.Stdout, which
// keeps the whole CLI unit-testable.
package cli

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"sort"
	"strings"

	"github.com/ErenA001/gonb-spam-filter/internal/dataset"
	"github.com/ErenA001/gonb-spam-filter/internal/eval"
	"github.com/ErenA001/gonb-spam-filter/internal/nb"
	"github.com/ErenA001/gonb-spam-filter/internal/tokenizer"
)

// Process exit codes.
const (
	ExitOK    = 0
	ExitError = 1 // runtime failure (I/O, corrupt model, ...)
	ExitUsage = 2 // wrong command line
)

const (
	defaultModelPath       = "model.json"
	defaultAlpha           = 1.0
	defaultTestRatio       = 0.3
	defaultSeed      int64 = 42
	defaultTopN            = 10
	defaultFolds           = 5
	percent                = 100.0
	// maxInputBytes caps how much text predict reads from stdin (1 MiB).
	maxInputBytes = 1 << 20
)

const usageText = `gonb - Naive Bayes text classifier

Usage:
  gonb train   --data data.csv [--model model.json] [--alpha 1.0]
  gonb predict [--model model.json] "text to classify"     (or read stdin)
  gonb eval    --data data.csv [--test-ratio 0.3] [--seed 42] [--alpha 1.0]
  gonb cv      --data data.csv [--folds 5] [--seed 42] [--alpha 1.0]
  gonb explain [--model model.json] [--top 10]
  gonb help
`

// errFlagParse marks a flag parsing failure that the flag package has
// already reported on stderr.
var errFlagParse = errors.New("invalid flags")

// usageError is a mistake in how the command was invoked.
type usageError struct{ msg string }

func (e usageError) Error() string { return e.msg }

func usagef(format string, args ...any) error {
	return usageError{msg: fmt.Sprintf(format, args...)}
}

// Run executes the CLI with the given arguments (without the program name)
// and returns the process exit code.
func Run(args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		fmt.Fprint(stderr, usageText)
		return ExitUsage
	}
	cmd, rest := args[0], args[1:]

	var err error
	switch cmd {
	case "train":
		err = runTrain(rest, stdout, stderr)
	case "predict":
		err = runPredict(rest, stdin, stdout, stderr)
	case "eval":
		err = runEval(rest, stdout, stderr)
	case "cv":
		err = runCV(rest, stdout, stderr)
	case "explain":
		err = runExplain(rest, stdout, stderr)
	case "help", "-h", "--help":
		fmt.Fprint(stdout, usageText)
		return ExitOK
	default:
		fmt.Fprintf(stderr, "gonb: unknown command %q\n\n%s", cmd, usageText)
		return ExitUsage
	}

	switch {
	case err == nil, errors.Is(err, flag.ErrHelp):
		return ExitOK
	case errors.Is(err, errFlagParse):
		return ExitUsage
	}
	fmt.Fprintf(stderr, "gonb %s: %v\n", cmd, err)
	var ue usageError
	if errors.As(err, &ue) {
		return ExitUsage
	}
	return ExitError
}

func newFlagSet(name string, stderr io.Writer) *flag.FlagSet {
	fs := flag.NewFlagSet("gonb "+name, flag.ContinueOnError)
	fs.SetOutput(stderr)
	return fs
}

// parseFlags parses args; the flag package already printed any problem.
func parseFlags(fs *flag.FlagSet, args []string) error {
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return err
		}
		return errFlagParse
	}
	return nil
}

// toExamples tokenizes dataset records into training examples.
func toExamples(tok *tokenizer.Tokenizer, records []dataset.Record) []nb.Example {
	examples := make([]nb.Example, len(records))
	for i, r := range records {
		examples[i] = nb.Example{Label: r.Label, Tokens: tok.Tokenize(r.Text)}
	}
	return examples
}

// predictFunc adapts a model and tokenizer to the eval.PredictFunc shape.
func predictFunc(m *nb.Model, tok *tokenizer.Tokenizer) eval.PredictFunc {
	return func(text string) (string, error) {
		p, err := m.Predict(tok.Tokenize(text))
		if err != nil {
			return "", err
		}
		return p.Label, nil
	}
}

// distinctLabels returns the sorted set of labels used in records.
func distinctLabels(records []dataset.Record) []string {
	set := make(map[string]struct{})
	for _, r := range records {
		set[r.Label] = struct{}{}
	}
	labels := make([]string, 0, len(set))
	for l := range set {
		labels = append(labels, l)
	}
	sort.Strings(labels)
	return labels
}

func runTrain(args []string, stdout, stderr io.Writer) error {
	fs := newFlagSet("train", stderr)
	dataPath := fs.String("data", "", "labeled CSV file with label,text rows (required)")
	modelPath := fs.String("model", defaultModelPath, "where to write the model")
	alpha := fs.Float64("alpha", defaultAlpha, "Laplace smoothing constant")
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if fs.NArg() > 0 {
		return usagef("unexpected arguments: %s", strings.Join(fs.Args(), " "))
	}
	if *dataPath == "" {
		return usagef("--data is required")
	}

	records, err := dataset.LoadCSVFile(*dataPath)
	if err != nil {
		return err
	}
	m, err := nb.Train(toExamples(tokenizer.Default(), records), *alpha)
	if err != nil {
		return err
	}
	if err := m.SaveFile(*modelPath); err != nil {
		return err
	}
	fmt.Fprintf(stdout, "trained on %d documents, %d classes %v, vocabulary %d tokens\n",
		m.NumDocs(), len(m.Classes()), m.Classes(), m.VocabSize())
	fmt.Fprintf(stdout, "model saved to %s\n", *modelPath)
	return nil
}

func runPredict(args []string, stdin io.Reader, stdout, stderr io.Writer) error {
	fs := newFlagSet("predict", stderr)
	modelPath := fs.String("model", defaultModelPath, "model file to use")
	if err := parseFlags(fs, args); err != nil {
		return err
	}

	text := strings.Join(fs.Args(), " ")
	if strings.TrimSpace(text) == "" {
		raw, err := io.ReadAll(io.LimitReader(stdin, maxInputBytes))
		if err != nil {
			return fmt.Errorf("reading stdin: %w", err)
		}
		text = string(raw)
	}
	if strings.TrimSpace(text) == "" {
		return usagef("no input text: pass it as an argument or on stdin")
	}

	m, err := nb.LoadFile(*modelPath)
	if err != nil {
		return err
	}
	pred, err := m.Predict(tokenizer.Default().Tokenize(text))
	if err != nil {
		return err
	}
	fmt.Fprintf(stdout, "prediction: %s (%.2f%%)\n", pred.Label, pred.Scores[0].Prob*percent)
	for _, s := range pred.Scores {
		fmt.Fprintf(stdout, "  %-12s %.4f\n", s.Label, s.Prob)
	}
	return nil
}

func runEval(args []string, stdout, stderr io.Writer) error {
	fs := newFlagSet("eval", stderr)
	dataPath := fs.String("data", "", "labeled CSV file with label,text rows (required)")
	testRatio := fs.Float64("test-ratio", defaultTestRatio, "fraction of each class held out for testing")
	seed := fs.Int64("seed", defaultSeed, "random seed for the train/test split")
	alpha := fs.Float64("alpha", defaultAlpha, "Laplace smoothing constant")
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if fs.NArg() > 0 {
		return usagef("unexpected arguments: %s", strings.Join(fs.Args(), " "))
	}
	if *dataPath == "" {
		return usagef("--data is required")
	}

	records, err := dataset.LoadCSVFile(*dataPath)
	if err != nil {
		return err
	}
	train, test, err := dataset.Split(records, *testRatio, *seed)
	if err != nil {
		return err
	}
	tok := tokenizer.Default()
	m, err := nb.Train(toExamples(tok, train), *alpha)
	if err != nil {
		return err
	}
	conf, err := eval.Evaluate(m.Classes(), test, predictFunc(m, tok))
	if err != nil {
		return err
	}
	fmt.Fprintf(stdout, "train: %d  test: %d  seed: %d  alpha: %g\n\n", len(train), len(test), *seed, *alpha)
	return eval.WriteReport(stdout, conf)
}

// runCV performs stratified k-fold cross-validation: every record is used for
// testing exactly once, so the result depends far less on one lucky split.
func runCV(args []string, stdout, stderr io.Writer) error {
	fs := newFlagSet("cv", stderr)
	dataPath := fs.String("data", "", "labeled CSV file with label,text rows (required)")
	k := fs.Int("folds", defaultFolds, "number of cross-validation folds (at least 2)")
	seed := fs.Int64("seed", defaultSeed, "random seed for the fold assignment")
	alpha := fs.Float64("alpha", defaultAlpha, "Laplace smoothing constant")
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if fs.NArg() > 0 {
		return usagef("unexpected arguments: %s", strings.Join(fs.Args(), " "))
	}
	if *dataPath == "" {
		return usagef("--data is required")
	}

	records, err := dataset.LoadCSVFile(*dataPath)
	if err != nil {
		return err
	}
	parts, err := dataset.Folds(records, *k, *seed)
	if err != nil {
		return err
	}

	// The matrix uses every label of the data set, not just the labels of one
	// fold's model: a class missing from a fold's training part must count as
	// misclassified instead of aborting the run.
	labels := distinctLabels(records)
	tok := tokenizer.Default()
	pooled := eval.NewConfusion(labels)
	var accs, f1s []float64

	fmt.Fprintf(stdout, "folds: %d  samples: %d  seed: %d  alpha: %g\n\n", *k, len(records), *seed, *alpha)
	fmt.Fprintf(stdout, "%-5s %-6s %-5s %-9s %s\n", "Fold", "Train", "Test", "Accuracy", "Macro F1")
	for i := range parts {
		var train []dataset.Record
		for j, p := range parts {
			if j != i {
				train = append(train, p...)
			}
		}
		m, err := nb.Train(toExamples(tok, train), *alpha)
		if err != nil {
			return fmt.Errorf("fold %d: %w", i+1, err)
		}
		conf, err := eval.Evaluate(labels, parts[i], predictFunc(m, tok))
		if err != nil {
			return fmt.Errorf("fold %d: %w", i+1, err)
		}
		if err := pooled.Merge(conf); err != nil {
			return err
		}
		accs = append(accs, conf.Accuracy())
		f1s = append(f1s, conf.MacroF1())
		fmt.Fprintf(stdout, "%-5d %-6d %-5d %-9.4f %.4f\n", i+1, len(train), len(parts[i]), conf.Accuracy(), conf.MacroF1())
	}

	accMean, accStd := eval.MeanStd(accs)
	f1Mean, f1Std := eval.MeanStd(f1s)
	fmt.Fprintf(stdout, "\nMean accuracy: %.4f ± %.4f (std over folds)\n", accMean, accStd)
	fmt.Fprintf(stdout, "Mean macro F1: %.4f ± %.4f\n\n", f1Mean, f1Std)
	fmt.Fprintln(stdout, "Pooled over all folds:")
	return eval.WriteReport(stdout, pooled)
}

func runExplain(args []string, stdout, stderr io.Writer) error {
	fs := newFlagSet("explain", stderr)
	modelPath := fs.String("model", defaultModelPath, "model file to inspect")
	top := fs.Int("top", defaultTopN, "number of tokens to list per class")
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if fs.NArg() > 0 {
		return usagef("unexpected arguments: %s", strings.Join(fs.Args(), " "))
	}
	m, err := nb.LoadFile(*modelPath)
	if err != nil {
		return err
	}
	for _, class := range m.Classes() {
		terms, err := m.Explain(class, *top)
		if err != nil {
			return err
		}
		fmt.Fprintf(stdout, "== %s ==\n", class)
		for _, t := range terms {
			fmt.Fprintf(stdout, "  %-20s %+.3f\n", t.Token, t.Score)
		}
		fmt.Fprintln(stdout)
	}
	return nil
}
