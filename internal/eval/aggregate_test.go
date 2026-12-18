package eval

import (
	"math"
	"testing"
)

func TestMerge(t *testing.T) {
	a := sampleConfusion(t) // [[4 2] [1 3]]
	b := sampleConfusion(t)
	if err := a.Merge(b); err != nil {
		t.Fatalf("Merge() error = %v", err)
	}
	want := [][]int{{8, 4}, {2, 6}}
	for i := range want {
		for j := range want[i] {
			if a.Matrix[i][j] != want[i][j] {
				t.Fatalf("Matrix = %v, want %v", a.Matrix, want)
			}
		}
	}
	if a.Total() != 20 {
		t.Errorf("Total() = %d, want 20", a.Total())
	}
	if b.Total() != 10 {
		t.Errorf("Merge modified its argument: Total() = %d, want 10", b.Total())
	}
}

func TestMergeLabelMismatch(t *testing.T) {
	a := NewConfusion([]string{"a", "b"})
	for _, other := range []*Confusion{
		NewConfusion([]string{"b", "a"}),
		NewConfusion([]string{"a", "b", "c"}),
	} {
		if err := a.Merge(other); err == nil {
			t.Errorf("Merge(%v) returned nil error", other.Labels)
		}
	}
}

func TestMeanStd(t *testing.T) {
	tests := []struct {
		name     string
		values   []float64
		wantMean float64
		wantStd  float64
	}{
		{"empty", nil, 0, 0},
		{"single", []float64{0.75}, 0.75, 0},
		{"identical", []float64{2, 2, 2}, 2, 0},
		{"classic example", []float64{2, 4, 4, 4, 5, 5, 7, 9}, 5, math.Sqrt(32.0 / 7.0)},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			mean, std := MeanStd(tc.values)
			if !approx(mean, tc.wantMean) || !approx(std, tc.wantStd) {
				t.Errorf("MeanStd(%v) = (%v, %v), want (%v, %v)", tc.values, mean, std, tc.wantMean, tc.wantStd)
			}
		})
	}
}
