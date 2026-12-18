package eval

import (
	"bytes"
	"errors"
	"math"
	"strings"
	"testing"

	"github.com/ErenA001/gonb-spam-filter/internal/dataset"
)

const tolerance = 1e-9

func approx(a, b float64) bool { return math.Abs(a-b) < tolerance }

// sampleConfusion builds:
//
//	actual spam: 3 predicted spam, 1 predicted ham
//	actual ham : 4 predicted ham,  2 predicted spam
func sampleConfusion(t *testing.T) *Confusion {
	t.Helper()
	c := NewConfusion([]string{"ham", "spam"})
	add := func(actual, predicted string, times int) {
		for i := 0; i < times; i++ {
			if err := c.Add(actual, predicted); err != nil {
				t.Fatalf("Add(%q,%q) error = %v", actual, predicted, err)
			}
		}
	}
	add("spam", "spam", 3)
	add("spam", "ham", 1)
	add("ham", "ham", 4)
	add("ham", "spam", 2)
	return c
}

func TestAccuracyAndMatrix(t *testing.T) {
	c := sampleConfusion(t)
	if got := c.Total(); got != 10 {
		t.Errorf("Total() = %d, want 10", got)
	}
	if got := c.Accuracy(); !approx(got, 0.7) {
		t.Errorf("Accuracy() = %v, want 0.7", got)
	}
	if c.Matrix[0][0] != 4 || c.Matrix[0][1] != 2 || c.Matrix[1][0] != 1 || c.Matrix[1][1] != 3 {
		t.Errorf("Matrix = %v, want [[4 2] [1 3]]", c.Matrix)
	}
}

func TestMetrics(t *testing.T) {
	m := sampleConfusion(t).Metrics()
	want := []ClassMetrics{
		{Label: "ham", Precision: 0.8, Recall: 4.0 / 6.0, F1: 8.0 / 11.0, Support: 6},
		{Label: "spam", Precision: 0.6, Recall: 0.75, F1: 2.0 / 3.0, Support: 4},
	}
	if len(m) != len(want) {
		t.Fatalf("Metrics() returned %d entries, want %d", len(m), len(want))
	}
	for i := range want {
		got := m[i]
		if got.Label != want[i].Label || got.Support != want[i].Support ||
			!approx(got.Precision, want[i].Precision) ||
			!approx(got.Recall, want[i].Recall) ||
			!approx(got.F1, want[i].F1) {
			t.Errorf("Metrics()[%d] = %+v, want %+v", i, got, want[i])
		}
	}
	if got, want := sampleConfusion(t).MacroF1(), (8.0/11.0+2.0/3.0)/2; !approx(got, want) {
		t.Errorf("MacroF1() = %v, want %v", got, want)
	}
}

func TestZeroDivisionYieldsZeroNotNaN(t *testing.T) {
	c := NewConfusion([]string{"a", "b", "c"})
	if err := c.Add("a", "a"); err != nil {
		t.Fatal(err)
	}
	if err := c.Add("b", "a"); err != nil {
		t.Fatal(err)
	}
	for _, m := range c.Metrics() {
		for _, v := range []float64{m.Precision, m.Recall, m.F1} {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				t.Errorf("class %q has non-finite metric: %+v", m.Label, m)
			}
		}
	}
	// "c" never appears and is never predicted: everything is 0 for it.
	if last := c.Metrics()[2]; last.Precision != 0 || last.Recall != 0 || last.F1 != 0 || last.Support != 0 {
		t.Errorf("class c metrics = %+v, want all zero", last)
	}
	// MacroF1 only averages classes with support: a (F1=2/3) and b (F1=0).
	if got := c.MacroF1(); !approx(got, 1.0/3.0) {
		t.Errorf("MacroF1() = %v, want 1/3", got)
	}
}

func TestEmptyConfusion(t *testing.T) {
	c := NewConfusion([]string{"a", "b"})
	if c.Accuracy() != 0 || c.Total() != 0 || c.MacroF1() != 0 {
		t.Errorf("empty confusion should report zeros, got acc=%v total=%d macro=%v",
			c.Accuracy(), c.Total(), c.MacroF1())
	}
}

func TestAddUnknownLabel(t *testing.T) {
	c := NewConfusion([]string{"a", "b"})
	if err := c.Add("zzz", "a"); !errors.Is(err, ErrUnknownLabel) {
		t.Errorf("Add(unknown actual) error = %v, want %v", err, ErrUnknownLabel)
	}
	if err := c.Add("a", "zzz"); !errors.Is(err, ErrUnknownLabel) {
		t.Errorf("Add(unknown predicted) error = %v, want %v", err, ErrUnknownLabel)
	}
	if c.Total() != 0 {
		t.Error("failed Add calls must not change the matrix")
	}
}

func TestEvaluate(t *testing.T) {
	samples := []dataset.Record{
		{Label: "spam", Text: "free"},
		{Label: "spam", Text: "free again"},
		{Label: "ham", Text: "hello"},
		{Label: "ham", Text: "free lunch"}, // misclassified by the fake predictor
	}
	predict := func(text string) (string, error) {
		if strings.Contains(text, "free") {
			return "spam", nil
		}
		return "ham", nil
	}
	c, err := Evaluate([]string{"ham", "spam"}, samples, predict)
	if err != nil {
		t.Fatalf("Evaluate() error = %v", err)
	}
	if got := c.Accuracy(); !approx(got, 0.75) {
		t.Errorf("Accuracy() = %v, want 0.75", got)
	}
}

func TestEvaluatePropagatesErrors(t *testing.T) {
	boom := errors.New("boom")
	samples := []dataset.Record{{Label: "a", Text: "x"}}

	_, err := Evaluate([]string{"a", "b"}, samples, func(string) (string, error) { return "", boom })
	if !errors.Is(err, boom) {
		t.Errorf("predictor error not propagated: %v", err)
	}
	_, err = Evaluate([]string{"a", "b"}, samples, func(string) (string, error) { return "zzz", nil })
	if !errors.Is(err, ErrUnknownLabel) {
		t.Errorf("unknown predicted label error = %v, want %v", err, ErrUnknownLabel)
	}
}

func TestWriteReport(t *testing.T) {
	var buf bytes.Buffer
	if err := WriteReport(&buf, sampleConfusion(t)); err != nil {
		t.Fatalf("WriteReport() error = %v", err)
	}
	out := buf.String()
	for _, want := range []string{"Accuracy: 0.7000 (10 samples)", "Precision", "Macro F1", "Confusion matrix", "ham", "spam"} {
		if !strings.Contains(out, want) {
			t.Errorf("report is missing %q:\n%s", want, out)
		}
	}
}
