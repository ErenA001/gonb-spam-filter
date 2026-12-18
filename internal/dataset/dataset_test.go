package dataset

import (
	"errors"
	"fmt"
	"math"
	"reflect"
	"strings"
	"testing"
)

func TestLoadCSV(t *testing.T) {
	input := `# hand-written test data
label,text

SPAM,"Win a FREE prize, now!"
ham,hello there
  spam  ,  padded text  
`
	got, err := LoadCSV(strings.NewReader(input))
	if err != nil {
		t.Fatalf("LoadCSV() error = %v", err)
	}
	want := []Record{
		{Label: "spam", Text: "Win a FREE prize, now!"},
		{Label: "ham", Text: "hello there"},
		{Label: "spam", Text: "padded text"},
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("LoadCSV() = %+v, want %+v", got, want)
	}
}

func TestLoadCSVWithoutHeaderAndWithBOM(t *testing.T) {
	got, err := LoadCSV(strings.NewReader("\ufeffspam,hello\nham,world\n"))
	if err != nil {
		t.Fatalf("LoadCSV() error = %v", err)
	}
	want := []Record{{Label: "spam", Text: "hello"}, {Label: "ham", Text: "world"}}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("LoadCSV() = %+v, want %+v", got, want)
	}
}

func TestLoadCSVErrors(t *testing.T) {
	tests := []struct {
		name  string
		input string
		want  error // nil means "any error"
	}{
		{"one field", "spam\n", nil},
		{"three fields", "a,b,c\n", nil},
		{"empty label", ",text\nham,x\n", nil},
		{"empty text", "spam,   \n", nil},
		{"empty input", "", ErrNoRecords},
		{"header only", "label,text\n", ErrNoRecords},
		{"comments only", "# nothing here\n", ErrNoRecords},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			recs, err := LoadCSV(strings.NewReader(tc.input))
			if err == nil {
				t.Fatalf("LoadCSV() = %+v, want an error", recs)
			}
			if tc.want != nil && !errors.Is(err, tc.want) {
				t.Errorf("LoadCSV() error = %v, want %v", err, tc.want)
			}
		})
	}
}

func TestLoadCSVFileMissing(t *testing.T) {
	if _, err := LoadCSVFile("does-not-exist.csv"); err == nil {
		t.Error("LoadCSVFile() on a missing file returned nil error")
	}
}

// makeRecords returns n spam and n ham records with unique texts.
func makeRecords(n int) []Record {
	var recs []Record
	for i := 0; i < n; i++ {
		recs = append(recs,
			Record{Label: "spam", Text: fmt.Sprintf("s%d", i)},
			Record{Label: "ham", Text: fmt.Sprintf("h%d", i)},
		)
	}
	return recs
}

func countLabel(recs []Record, label string) int {
	n := 0
	for _, r := range recs {
		if r.Label == label {
			n++
		}
	}
	return n
}

func TestSplitIsStratifiedPartition(t *testing.T) {
	recs := makeRecords(10)
	train, test, err := Split(recs, 0.3, 1)
	if err != nil {
		t.Fatalf("Split() error = %v", err)
	}
	if len(train) != 14 || len(test) != 6 {
		t.Fatalf("sizes train=%d test=%d, want 14 and 6", len(train), len(test))
	}
	for _, label := range []string{"spam", "ham"} {
		if got := countLabel(test, label); got != 3 {
			t.Errorf("test has %d %q records, want 3", got, label)
		}
	}
	seen := make(map[string]int)
	for _, r := range append(append([]Record{}, train...), test...) {
		seen[r.Text]++
	}
	if len(seen) != len(recs) {
		t.Errorf("union has %d distinct records, want %d", len(seen), len(recs))
	}
	for text, n := range seen {
		if n != 1 {
			t.Errorf("record %q appears %d times across train+test", text, n)
		}
	}
}

func TestSplitIsDeterministic(t *testing.T) {
	recs := makeRecords(20)
	train1, test1, err := Split(recs, 0.25, 42)
	if err != nil {
		t.Fatalf("Split() error = %v", err)
	}
	train2, test2, err := Split(recs, 0.25, 42)
	if err != nil {
		t.Fatalf("Split() error = %v", err)
	}
	if !reflect.DeepEqual(train1, train2) || !reflect.DeepEqual(test1, test2) {
		t.Error("Split() with the same seed returned different results")
	}
}

func TestSplitDoesNotMutateInput(t *testing.T) {
	recs := makeRecords(6)
	snapshot := append([]Record(nil), recs...)
	if _, _, err := Split(recs, 0.5, 7); err != nil {
		t.Fatalf("Split() error = %v", err)
	}
	if !reflect.DeepEqual(recs, snapshot) {
		t.Error("Split() modified its input slice")
	}
}

func TestSplitSingletonClassStaysInTrain(t *testing.T) {
	recs := []Record{{Label: "rare", Text: "only one"}}
	for i := 0; i < 5; i++ {
		recs = append(recs, Record{Label: "common", Text: fmt.Sprintf("c%d", i)})
	}
	train, test, err := Split(recs, 0.4, 3)
	if err != nil {
		t.Fatalf("Split() error = %v", err)
	}
	if countLabel(test, "rare") != 0 || countLabel(train, "rare") != 1 {
		t.Errorf("singleton class should be only in train; train=%+v test=%+v", train, test)
	}
	if got := countLabel(test, "common"); got != 2 {
		t.Errorf("test has %d common records, want 2", got)
	}
}

func TestSplitInvalidRatio(t *testing.T) {
	recs := makeRecords(3)
	for _, ratio := range []float64{0, 1, -0.5, 1.5, math.NaN()} {
		if _, _, err := Split(recs, ratio, 1); err == nil {
			t.Errorf("Split(ratio=%v) returned nil error", ratio)
		}
	}
}
