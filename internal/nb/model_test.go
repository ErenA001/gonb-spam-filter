package nb

import (
	"errors"
	"math"
	"slices"
	"testing"
)

// tinyExamples is a hand-checkable corpus:
//
//	spam tokens: win1 free3 prize1 cash1  (6 total)
//	ham  tokens: meeting2 tomorrow2 lunch1 (5 total)
//	vocabulary size: 7
func tinyExamples() []Example {
	return []Example{
		{Label: "spam", Tokens: []string{"win", "free", "prize"}},
		{Label: "spam", Tokens: []string{"free", "free", "cash"}},
		{Label: "ham", Tokens: []string{"meeting", "tomorrow"}},
		{Label: "ham", Tokens: []string{"lunch", "tomorrow", "meeting"}},
	}
}

func trainTiny(t *testing.T) *Model {
	t.Helper()
	m, err := Train(tinyExamples(), 1.0)
	if err != nil {
		t.Fatalf("Train() error = %v", err)
	}
	return m
}

func TestTrainErrors(t *testing.T) {
	oneClass := []Example{
		{Label: "a", Tokens: []string{"x"}},
		{Label: "a", Tokens: []string{"y"}},
	}
	emptyLabel := []Example{
		{Label: "a", Tokens: []string{"x"}},
		{Label: "", Tokens: []string{"y"}},
	}
	tests := []struct {
		name     string
		examples []Example
		alpha    float64
		want     error
	}{
		{"no examples", nil, 1, ErrNoExamples},
		{"zero alpha", tinyExamples(), 0, ErrInvalidAlpha},
		{"negative alpha", tinyExamples(), -1, ErrInvalidAlpha},
		{"NaN alpha", tinyExamples(), math.NaN(), ErrInvalidAlpha},
		{"infinite alpha", tinyExamples(), math.Inf(1), ErrInvalidAlpha},
		{"single class", oneClass, 1, ErrTooFewClasses},
		{"empty label", emptyLabel, 1, ErrEmptyLabel},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, err := Train(tc.examples, tc.alpha)
			if !errors.Is(err, tc.want) {
				t.Fatalf("Train() error = %v, want %v", err, tc.want)
			}
		})
	}
}

func TestTrainCounts(t *testing.T) {
	m := trainTiny(t)
	if got := m.NumDocs(); got != 4 {
		t.Errorf("NumDocs() = %d, want 4", got)
	}
	if got := m.VocabSize(); got != 7 {
		t.Errorf("VocabSize() = %d, want 7", got)
	}
	if got, want := m.Classes(), []string{"ham", "spam"}; !slices.Equal(got, want) {
		t.Errorf("Classes() = %v, want %v", got, want)
	}
	if got := m.TokenCounts["spam"]["free"]; got != 3 {
		t.Errorf("count(spam, free) = %d, want 3", got)
	}
	if m.classTotals["spam"] != 6 || m.classTotals["ham"] != 5 {
		t.Errorf("classTotals = %v, want spam=6 ham=5", m.classTotals)
	}
}

func TestPredictLabels(t *testing.T) {
	m := trainTiny(t)
	tests := []struct {
		name   string
		tokens []string
		want   string
	}{
		{"spam words", []string{"free", "prize"}, "spam"},
		{"single spam word", []string{"cash"}, "spam"},
		{"ham word", []string{"meeting"}, "ham"},
		{"several ham words", []string{"tomorrow", "lunch"}, "ham"},
		{"mixed evidence follows the majority", []string{"free", "meeting", "meeting"}, "ham"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			pred, err := m.Predict(tc.tokens)
			if err != nil {
				t.Fatalf("Predict() error = %v", err)
			}
			if pred.Label != tc.want {
				t.Errorf("Predict(%v).Label = %q, want %q (scores %+v)", tc.tokens, pred.Label, tc.want, pred.Scores)
			}
			if pred.Scores[0].Label != pred.Label {
				t.Errorf("Scores[0] = %q, want it to equal Label %q", pred.Scores[0].Label, pred.Label)
			}
		})
	}
}

func TestPredictProbabilitiesSumToOne(t *testing.T) {
	m := trainTiny(t)
	pred, err := m.Predict([]string{"free", "meeting", "cash"})
	if err != nil {
		t.Fatalf("Predict() error = %v", err)
	}
	var sum float64
	for _, s := range pred.Scores {
		if s.Prob < 0 || s.Prob > 1 {
			t.Errorf("probability of %q = %v, want within [0,1]", s.Label, s.Prob)
		}
		sum += s.Prob
	}
	if math.Abs(sum-1) > 1e-9 {
		t.Errorf("probabilities sum to %v, want 1", sum)
	}
}

func TestPredictUnknownTokensFallBackToPrior(t *testing.T) {
	m := trainTiny(t)
	for _, tokens := range [][]string{{"zzz", "qqq"}, nil} {
		pred, err := m.Predict(tokens)
		if err != nil {
			t.Fatalf("Predict() error = %v", err)
		}
		for _, s := range pred.Scores {
			if math.Abs(s.Prob-0.5) > 1e-9 {
				t.Errorf("Predict(%v): P(%s) = %v, want 0.5 (equal priors)", tokens, s.Label, s.Prob)
			}
		}
		if pred.Label != "ham" {
			t.Errorf("tie should be broken alphabetically, got %q", pred.Label)
		}
	}
}

func TestPredictLongDocumentDoesNotUnderflow(t *testing.T) {
	m := trainTiny(t)
	const length = 10000
	tokens := make([]string, length)
	for i := range tokens {
		tokens[i] = "free"
	}
	pred, err := m.Predict(tokens)
	if err != nil {
		t.Fatalf("Predict() error = %v", err)
	}
	// exp(-745) is already 0 in float64, so a naive product of probabilities
	// would have collapsed to 0 for both classes.
	const underflowThreshold = -745.0
	if pred.Scores[0].LogProb >= underflowThreshold {
		t.Fatalf("test is not exercising underflow: log prob = %v", pred.Scores[0].LogProb)
	}
	if pred.Label != "spam" {
		t.Errorf("Label = %q, want spam", pred.Label)
	}
	var sum float64
	for _, s := range pred.Scores {
		if math.IsNaN(s.Prob) || math.IsInf(s.LogProb, 0) {
			t.Fatalf("non-finite score: %+v", s)
		}
		sum += s.Prob
	}
	if math.Abs(sum-1) > 1e-9 {
		t.Errorf("probabilities sum to %v, want 1", sum)
	}
}

func TestSmoothingKeepsLogProbFinite(t *testing.T) {
	m := trainTiny(t)
	// "cash" never occurs in ham; without smoothing log P would be -Inf.
	pred, err := m.Predict([]string{"cash", "win", "prize"})
	if err != nil {
		t.Fatalf("Predict() error = %v", err)
	}
	for _, s := range pred.Scores {
		if math.IsInf(s.LogProb, 0) || math.IsNaN(s.LogProb) {
			t.Errorf("class %q has non-finite log prob %v", s.Label, s.LogProb)
		}
	}
}

func TestPredictUntrainedModel(t *testing.T) {
	var m Model
	if _, err := m.Predict([]string{"x"}); !errors.Is(err, ErrUntrained) {
		t.Errorf("Predict() error = %v, want %v", err, ErrUntrained)
	}
}

func TestExplain(t *testing.T) {
	m := trainTiny(t)

	spam, err := m.Explain("spam", 2)
	if err != nil {
		t.Fatalf("Explain(spam) error = %v", err)
	}
	if len(spam) != 2 || spam[0].Token != "free" || spam[1].Token != "cash" {
		t.Errorf("Explain(spam, 2) = %+v, want [free cash]", spam)
	}
	if spam[0].Score <= 0 {
		t.Errorf("top spam term should have a positive score, got %v", spam[0].Score)
	}

	ham, err := m.Explain("ham", 3)
	if err != nil {
		t.Fatalf("Explain(ham) error = %v", err)
	}
	var tokens []string
	for _, term := range ham {
		tokens = append(tokens, term.Token)
	}
	if want := []string{"meeting", "tomorrow", "lunch"}; !slices.Equal(tokens, want) {
		t.Errorf("Explain(ham, 3) tokens = %v, want %v", tokens, want)
	}

	all, err := m.Explain("ham", 100)
	if err != nil {
		t.Fatalf("Explain(ham, 100) error = %v", err)
	}
	if len(all) != m.VocabSize() {
		t.Errorf("Explain with large n returned %d terms, want %d", len(all), m.VocabSize())
	}
}

func TestExplainErrors(t *testing.T) {
	m := trainTiny(t)
	if _, err := m.Explain("nope", 3); !errors.Is(err, ErrUnknownClass) {
		t.Errorf("unknown class error = %v, want %v", err, ErrUnknownClass)
	}
	for _, n := range []int{0, -1} {
		if _, err := m.Explain("spam", n); !errors.Is(err, ErrInvalidTopN) {
			t.Errorf("Explain(n=%d) error = %v, want %v", n, err, ErrInvalidTopN)
		}
	}
}
