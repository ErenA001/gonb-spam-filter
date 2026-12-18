// Package eval computes classification metrics from predictions.
package eval

import (
	"errors"
	"fmt"
	"io"
	"strings"
	"text/tabwriter"

	"github.com/ErenA001/gonb-spam-filter/internal/dataset"
)

// tabPadding is the number of spaces between report columns.
const tabPadding = 2

// ErrUnknownLabel is returned when a label is not one of the matrix labels.
var ErrUnknownLabel = errors.New("eval: unknown label")

// PredictFunc classifies one text and returns the predicted label.
type PredictFunc func(text string) (string, error)

// Confusion is a confusion matrix. Matrix[i][j] counts samples whose actual
// label is Labels[i] and whose predicted label is Labels[j].
type Confusion struct {
	Labels []string
	Matrix [][]int
	index  map[string]int
}

// ClassMetrics holds per-class precision, recall and F1. Metrics whose
// denominator is zero are reported as 0 rather than NaN.
type ClassMetrics struct {
	Label     string
	Precision float64
	Recall    float64
	F1        float64
	Support   int // number of samples whose actual label is this class
}

// NewConfusion creates an empty matrix for the given labels (order is kept).
func NewConfusion(labels []string) *Confusion {
	c := &Confusion{
		Labels: append([]string(nil), labels...),
		Matrix: make([][]int, len(labels)),
		index:  make(map[string]int, len(labels)),
	}
	for i, l := range c.Labels {
		c.Matrix[i] = make([]int, len(labels))
		c.index[l] = i
	}
	return c
}

// Add records one prediction.
func (c *Confusion) Add(actual, predicted string) error {
	a, ok := c.index[actual]
	if !ok {
		return fmt.Errorf("%w: actual %q", ErrUnknownLabel, actual)
	}
	p, ok := c.index[predicted]
	if !ok {
		return fmt.Errorf("%w: predicted %q", ErrUnknownLabel, predicted)
	}
	c.Matrix[a][p]++
	return nil
}

// Total returns the number of recorded samples.
func (c *Confusion) Total() int {
	total := 0
	for _, row := range c.Matrix {
		for _, v := range row {
			total += v
		}
	}
	return total
}

// Accuracy returns the fraction of correct predictions (0 when empty).
func (c *Confusion) Accuracy() float64 {
	correct := 0
	for i := range c.Matrix {
		correct += c.Matrix[i][i]
	}
	return safeDiv(float64(correct), float64(c.Total()))
}

// Metrics returns precision, recall and F1 for each label, in label order.
func (c *Confusion) Metrics() []ClassMetrics {
	n := len(c.Labels)
	colSums := make([]int, n)
	for _, row := range c.Matrix {
		for j, v := range row {
			colSums[j] += v
		}
	}
	out := make([]ClassMetrics, n)
	for i, label := range c.Labels {
		support := 0
		for _, v := range c.Matrix[i] {
			support += v
		}
		tp := float64(c.Matrix[i][i])
		p := safeDiv(tp, float64(colSums[i]))
		r := safeDiv(tp, float64(support))
		out[i] = ClassMetrics{
			Label:     label,
			Precision: p,
			Recall:    r,
			F1:        safeDiv(2*p*r, p+r),
			Support:   support,
		}
	}
	return out
}

// MacroF1 is the unweighted mean F1 over classes that have at least one
// actual sample (0 when there are none).
func (c *Confusion) MacroF1() float64 {
	var sum float64
	classes := 0
	for _, m := range c.Metrics() {
		if m.Support > 0 {
			sum += m.F1
			classes++
		}
	}
	return safeDiv(sum, float64(classes))
}

// Evaluate classifies every sample with predict and returns the confusion
// matrix over labels.
func Evaluate(labels []string, samples []dataset.Record, predict PredictFunc) (*Confusion, error) {
	c := NewConfusion(labels)
	for i, s := range samples {
		got, err := predict(s.Text)
		if err != nil {
			return nil, fmt.Errorf("eval: sample %d: %w", i, err)
		}
		if err := c.Add(s.Label, got); err != nil {
			return nil, fmt.Errorf("eval: sample %d: %w", i, err)
		}
	}
	return c, nil
}

// WriteReport prints accuracy, per-class metrics, macro F1 and the confusion
// matrix as aligned plain text.
func WriteReport(w io.Writer, c *Confusion) error {
	var b strings.Builder
	fmt.Fprintf(&b, "Accuracy: %.4f (%d samples)\n\n", c.Accuracy(), c.Total())

	tw := tabwriter.NewWriter(&b, 0, 0, tabPadding, ' ', 0)
	fmt.Fprintln(tw, "Class\tPrecision\tRecall\tF1\tSupport")
	for _, m := range c.Metrics() {
		fmt.Fprintf(tw, "%s\t%.4f\t%.4f\t%.4f\t%d\n", m.Label, m.Precision, m.Recall, m.F1, m.Support)
	}
	if err := tw.Flush(); err != nil {
		return err
	}

	fmt.Fprintf(&b, "\nMacro F1: %.4f\n\n", c.MacroF1())
	fmt.Fprintln(&b, "Confusion matrix (rows = actual, columns = predicted):")
	tw = tabwriter.NewWriter(&b, 0, 0, tabPadding, ' ', 0)
	fmt.Fprintln(tw, "\t"+strings.Join(c.Labels, "\t"))
	for i, label := range c.Labels {
		fmt.Fprint(tw, label)
		for _, v := range c.Matrix[i] {
			fmt.Fprintf(tw, "\t%d", v)
		}
		fmt.Fprintln(tw)
	}
	if err := tw.Flush(); err != nil {
		return err
	}
	_, err := io.WriteString(w, b.String())
	return err
}

// safeDiv returns num/den, or 0 when den is 0.
func safeDiv(num, den float64) float64 {
	if den == 0 {
		return 0
	}
	return num / den
}
