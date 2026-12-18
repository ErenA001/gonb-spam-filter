package dataset

import (
	"reflect"
	"testing"
)

func TestFoldsPartitionAndStratification(t *testing.T) {
	recs := makeRecords(10) // 10 spam + 10 ham, unique texts
	folds, err := Folds(recs, 5, 1)
	if err != nil {
		t.Fatalf("Folds() error = %v", err)
	}
	if len(folds) != 5 {
		t.Fatalf("got %d folds, want 5", len(folds))
	}
	seen := make(map[string]int)
	for i, f := range folds {
		if len(f) != 4 {
			t.Errorf("fold %d has %d records, want 4", i, len(f))
		}
		if countLabel(f, "spam") != 2 || countLabel(f, "ham") != 2 {
			t.Errorf("fold %d is not stratified: %+v", i, f)
		}
		for _, r := range f {
			seen[r.Text]++
		}
	}
	if len(seen) != len(recs) {
		t.Errorf("folds cover %d distinct records, want %d", len(seen), len(recs))
	}
	for text, n := range seen {
		if n != 1 {
			t.Errorf("record %q appears in %d folds", text, n)
		}
	}
}

func TestFoldsSizesDifferByAtMostOne(t *testing.T) {
	recs := makeRecords(5) // 10 records
	folds, err := Folds(recs, 3, 9)
	if err != nil {
		t.Fatalf("Folds() error = %v", err)
	}
	minSize, maxSize := len(recs), 0
	total := 0
	for _, f := range folds {
		if len(f) < minSize {
			minSize = len(f)
		}
		if len(f) > maxSize {
			maxSize = len(f)
		}
		total += len(f)
	}
	if maxSize-minSize > 1 || minSize == 0 {
		t.Errorf("fold sizes range %d..%d, want a spread of at most 1 and no empty fold", minSize, maxSize)
	}
	if total != len(recs) {
		t.Errorf("folds hold %d records, want %d", total, len(recs))
	}
}

func TestFoldsDeterministicAndSeedSensitive(t *testing.T) {
	recs := makeRecords(20)
	a, err := Folds(recs, 4, 42)
	if err != nil {
		t.Fatalf("Folds() error = %v", err)
	}
	b, err := Folds(recs, 4, 42)
	if err != nil {
		t.Fatalf("Folds() error = %v", err)
	}
	if !reflect.DeepEqual(a, b) {
		t.Error("Folds() with the same seed returned different results")
	}
	c, err := Folds(recs, 4, 43)
	if err != nil {
		t.Fatalf("Folds() error = %v", err)
	}
	if reflect.DeepEqual(a, c) {
		t.Error("different seeds produced identical folds (shuffle not applied?)")
	}
}

func TestFoldsDoesNotMutateInput(t *testing.T) {
	recs := makeRecords(6)
	snapshot := append([]Record(nil), recs...)
	if _, err := Folds(recs, 3, 7); err != nil {
		t.Fatalf("Folds() error = %v", err)
	}
	if !reflect.DeepEqual(recs, snapshot) {
		t.Error("Folds() modified its input slice")
	}
}

func TestFoldsInvalidArguments(t *testing.T) {
	recs := makeRecords(2) // 4 records
	for _, k := range []int{-1, 0, 1, 5} {
		if _, err := Folds(recs, k, 1); err == nil {
			t.Errorf("Folds(k=%d) returned nil error", k)
		}
	}
	if _, err := Folds(nil, 2, 1); err == nil {
		t.Error("Folds(nil) returned nil error")
	}
}
