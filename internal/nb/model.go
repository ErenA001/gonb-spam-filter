// Package nb implements a multinomial Naive Bayes classifier over tokens.
//
// The package knows nothing about text: callers tokenize first and pass
// []string. That keeps the math testable in isolation.
//
// For a class c and tokens w1..wn the (unnormalized) log posterior is
//
//	log P(c) + sum_i log( (count(c,wi) + alpha) / (total(c) + alpha*V) )
//
// where V is the vocabulary size and alpha the Laplace smoothing constant.
// Everything is computed in log space to avoid floating point underflow.
package nb

import (
	"errors"
	"fmt"
	"math"
	"sort"
)

const (
	// SchemaVersion is the version written to and required from model files.
	SchemaVersion = 1
	// MinClasses is the minimum number of distinct labels needed to train.
	MinClasses = 2
)

// Sentinel errors returned by this package.
var (
	ErrNoExamples         = errors.New("nb: no training examples")
	ErrTooFewClasses      = fmt.Errorf("nb: need at least %d classes", MinClasses)
	ErrInvalidAlpha       = errors.New("nb: alpha must be a positive finite number")
	ErrEmptyLabel         = errors.New("nb: example has an empty label")
	ErrUntrained          = errors.New("nb: model has no classes")
	ErrUnknownClass       = errors.New("nb: unknown class")
	ErrInvalidTopN        = errors.New("nb: n must be positive")
	ErrCorruptModel       = errors.New("nb: corrupt model")
	ErrUnsupportedVersion = errors.New("nb: unsupported model version")
)

// Example is one labeled, already tokenized training document.
type Example struct {
	Label  string
	Tokens []string
}

// ClassScore is the score of one class for a prediction.
type ClassScore struct {
	Label   string
	LogProb float64 // unnormalized log posterior
	Prob    float64 // normalized posterior, sums to 1 across classes
}

// Prediction is the result of classifying one document. Scores are sorted
// from most to least likely; Label is Scores[0].Label.
type Prediction struct {
	Label  string
	Scores []ClassScore
}

// TermScore is a token with its log-ratio score for a class.
type TermScore struct {
	Token string
	Score float64
}

// Model holds the sufficient statistics of a trained classifier. Exported
// fields are what gets persisted as JSON; everything else is derived.
type Model struct {
	Version     int                       `json:"version"`
	Alpha       float64                   `json:"alpha"`
	DocCounts   map[string]int            `json:"doc_counts"`   // class -> number of documents
	TokenCounts map[string]map[string]int `json:"token_counts"` // class -> token -> occurrences

	// Derived by prepare().
	classes     []string       // sorted class labels
	totalDocs   int            // sum of DocCounts
	classTotals map[string]int // class -> total token occurrences
	tokenTotals map[string]int // token -> occurrences over all classes (also the vocabulary)
	grandTotal  int            // total token occurrences
	vocabSize   int
}

// Train builds a model from examples using Laplace smoothing constant alpha.
// alpha = 1 is classic add-one smoothing.
func Train(examples []Example, alpha float64) (*Model, error) {
	if !validAlpha(alpha) {
		return nil, ErrInvalidAlpha
	}
	if len(examples) == 0 {
		return nil, ErrNoExamples
	}
	m := &Model{
		Version:     SchemaVersion,
		Alpha:       alpha,
		DocCounts:   make(map[string]int),
		TokenCounts: make(map[string]map[string]int),
	}
	for i, ex := range examples {
		if ex.Label == "" {
			return nil, fmt.Errorf("%w (example %d)", ErrEmptyLabel, i)
		}
		m.DocCounts[ex.Label]++
		counts, ok := m.TokenCounts[ex.Label]
		if !ok {
			counts = make(map[string]int)
			m.TokenCounts[ex.Label] = counts
		}
		for _, tok := range ex.Tokens {
			counts[tok]++
		}
	}
	if len(m.DocCounts) < MinClasses {
		return nil, ErrTooFewClasses
	}
	m.prepare()
	return m, nil
}

// validAlpha reports whether a is usable as a smoothing constant.
func validAlpha(a float64) bool {
	return a > 0 && !math.IsInf(a, 0) // NaN fails a > 0
}

// prepare recomputes all derived fields from the exported counts.
func (m *Model) prepare() {
	m.classes = make([]string, 0, len(m.DocCounts))
	m.totalDocs = 0
	for c, n := range m.DocCounts {
		m.classes = append(m.classes, c)
		m.totalDocs += n
	}
	sort.Strings(m.classes)

	m.classTotals = make(map[string]int, len(m.classes))
	m.tokenTotals = make(map[string]int)
	m.grandTotal = 0
	for _, c := range m.classes {
		for tok, n := range m.TokenCounts[c] {
			m.classTotals[c] += n
			m.tokenTotals[tok] += n
			m.grandTotal += n
		}
	}
	m.vocabSize = len(m.tokenTotals)
}

// Classes returns the sorted class labels.
func (m *Model) Classes() []string {
	return append([]string(nil), m.classes...)
}

// NumDocs returns the number of training documents.
func (m *Model) NumDocs() int { return m.totalDocs }

// VocabSize returns the number of distinct tokens seen in training.
func (m *Model) VocabSize() int { return m.vocabSize }

// Predict classifies a tokenized document. Tokens never seen in training are
// ignored: they carry no information the model could have learned.
func (m *Model) Predict(tokens []string) (Prediction, error) {
	if len(m.classes) == 0 {
		return Prediction{}, ErrUntrained
	}
	denomBase := m.Alpha * float64(m.vocabSize)
	scores := make([]ClassScore, 0, len(m.classes))
	for _, c := range m.classes {
		logProb := math.Log(float64(m.DocCounts[c]) / float64(m.totalDocs))
		denom := float64(m.classTotals[c]) + denomBase
		counts := m.TokenCounts[c]
		for _, tok := range tokens {
			if _, known := m.tokenTotals[tok]; !known {
				continue
			}
			logProb += math.Log((float64(counts[tok]) + m.Alpha) / denom)
		}
		scores = append(scores, ClassScore{Label: c, LogProb: logProb})
	}
	normalize(scores)
	// scores were built in sorted label order and the sort is stable, so
	// ties are broken alphabetically and results are deterministic.
	sort.SliceStable(scores, func(i, j int) bool {
		return scores[i].LogProb > scores[j].LogProb
	})
	return Prediction{Label: scores[0].Label, Scores: scores}, nil
}

// normalize fills Prob using the log-sum-exp trick: subtracting the maximum
// log score first guarantees at least one term equals 1, so the sum is >= 1
// and nothing underflows to 0/0.
func normalize(scores []ClassScore) {
	maxLog := math.Inf(-1)
	for _, s := range scores {
		if s.LogProb > maxLog {
			maxLog = s.LogProb
		}
	}
	var sum float64
	for i := range scores {
		scores[i].Prob = math.Exp(scores[i].LogProb - maxLog)
		sum += scores[i].Prob
	}
	for i := range scores {
		scores[i].Prob /= sum
	}
}

// Explain returns the n tokens that most strongly indicate class, ranked by
//
//	log P(token | class) - log P(token | all other classes)
//
// (both smoothed with the model's alpha). Ties are broken alphabetically.
func (m *Model) Explain(class string, n int) ([]TermScore, error) {
	if n <= 0 {
		return nil, ErrInvalidTopN
	}
	if _, ok := m.DocCounts[class]; !ok {
		return nil, fmt.Errorf("%w: %q", ErrUnknownClass, class)
	}
	smoothing := m.Alpha * float64(m.vocabSize)
	classDen := float64(m.classTotals[class]) + smoothing
	restDen := float64(m.grandTotal-m.classTotals[class]) + smoothing
	counts := m.TokenCounts[class]

	terms := make([]TermScore, 0, m.vocabSize)
	for tok, total := range m.tokenTotals {
		inClass := counts[tok]
		inRest := total - inClass
		score := math.Log((float64(inClass)+m.Alpha)/classDen) -
			math.Log((float64(inRest)+m.Alpha)/restDen)
		terms = append(terms, TermScore{Token: tok, Score: score})
	}
	sort.Slice(terms, func(i, j int) bool {
		if terms[i].Score != terms[j].Score {
			return terms[i].Score > terms[j].Score
		}
		return terms[i].Token < terms[j].Token
	})
	if len(terms) > n {
		terms = terms[:n]
	}
	return terms, nil
}
