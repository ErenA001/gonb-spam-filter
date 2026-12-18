package dataset

import (
	"fmt"
	"math/rand"
	"sort"
)

// Folds partitions records into k disjoint folds for cross-validation.
//
// The partition is stratified: each class is shuffled (with a seeded rng) and
// dealt round-robin over the folds, continuing the counter across classes so
// fold sizes differ by at most one. Every record lands in exactly one fold,
// every fold is non-empty, and the same records and seed always give the same
// result. The input slice is not modified.
func Folds(records []Record, k int, seed int64) ([][]Record, error) {
	if k < 2 {
		return nil, fmt.Errorf("dataset: folds must be at least 2, got %d", k)
	}
	if k > len(records) {
		return nil, fmt.Errorf("dataset: %d folds requested but only %d records", k, len(records))
	}
	groups := make(map[string][]Record)
	for _, rec := range records {
		groups[rec.Label] = append(groups[rec.Label], rec)
	}
	labels := make([]string, 0, len(groups))
	for l := range groups {
		labels = append(labels, l)
	}
	sort.Strings(labels) // fixed order => the rng is consumed deterministically

	rng := rand.New(rand.NewSource(seed))
	folds := make([][]Record, k)
	next := 0
	for _, l := range labels {
		g := groups[l]
		rng.Shuffle(len(g), func(i, j int) { g[i], g[j] = g[j], g[i] })
		for _, rec := range g {
			folds[next%k] = append(folds[next%k], rec)
			next++
		}
	}
	return folds, nil
}
