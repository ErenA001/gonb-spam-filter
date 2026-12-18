package eval

import (
	"fmt"
	"math"
	"slices"
)

// Merge adds the counts of o into c. Both matrices must have the same labels
// in the same order. It is used to pool the folds of a cross-validation run.
func (c *Confusion) Merge(o *Confusion) error {
	if !slices.Equal(c.Labels, o.Labels) {
		return fmt.Errorf("eval: cannot merge matrices with different labels: %v vs %v", c.Labels, o.Labels)
	}
	for i := range c.Matrix {
		for j := range c.Matrix[i] {
			c.Matrix[i][j] += o.Matrix[i][j]
		}
	}
	return nil
}

// MeanStd returns the mean and the sample standard deviation (n-1
// denominator) of values. Both are 0 for no values; std is 0 for one value.
func MeanStd(values []float64) (mean, std float64) {
	if len(values) == 0 {
		return 0, 0
	}
	var sum float64
	for _, v := range values {
		sum += v
	}
	mean = sum / float64(len(values))
	if len(values) < 2 {
		return mean, 0
	}
	var sq float64
	for _, v := range values {
		d := v - mean
		sq += d * d
	}
	return mean, math.Sqrt(sq / float64(len(values)-1))
}
