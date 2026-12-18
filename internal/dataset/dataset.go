// Package dataset reads labeled messages from CSV and splits them into
// reproducible train/test sets.
package dataset

import (
	"bufio"
	"bytes"
	"encoding/csv"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand"
	"os"
	"sort"
	"strings"
)

const (
	// fieldsPerRecord is the number of CSV columns: label,text.
	fieldsPerRecord = 2
	// commentPrefix starts a comment line in a dataset file.
	commentPrefix = '#'
	// headerLabel and headerText identify an optional header row.
	headerLabel = "label"
	headerText  = "text"
)

// utf8BOM is the byte order mark some editors (Excel) prepend to CSV files.
var utf8BOM = []byte{0xEF, 0xBB, 0xBF}

// ErrNoRecords is returned when a dataset contains no usable rows.
var ErrNoRecords = errors.New("dataset: no records")

// Record is one labeled message.
type Record struct {
	Label string
	Text  string
}

// LoadCSV parses "label,text" rows. Labels are trimmed and lowercased, texts
// are trimmed. Blank lines and lines starting with '#' are skipped, a leading
// "label,text" header row and a UTF-8 BOM are tolerated. Texts containing
// commas must be quoted, as usual in CSV.
func LoadCSV(r io.Reader) ([]Record, error) {
	br := bufio.NewReader(r)
	if err := skipBOM(br); err != nil {
		return nil, fmt.Errorf("dataset: reading input: %w", err)
	}
	cr := csv.NewReader(br)
	cr.FieldsPerRecord = fieldsPerRecord
	cr.Comment = commentPrefix

	var records []Record
	first := true
	for {
		row, err := cr.Read()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, fmt.Errorf("dataset: %w", err)
		}
		line, _ := cr.FieldPos(0)
		label := strings.ToLower(strings.TrimSpace(row[0]))
		text := strings.TrimSpace(row[1])
		if first {
			first = false
			if label == headerLabel && strings.ToLower(text) == headerText {
				continue
			}
		}
		if label == "" {
			return nil, fmt.Errorf("dataset: line %d: empty label", line)
		}
		if text == "" {
			return nil, fmt.Errorf("dataset: line %d: empty text", line)
		}
		records = append(records, Record{Label: label, Text: text})
	}
	if len(records) == 0 {
		return nil, ErrNoRecords
	}
	return records, nil
}

// LoadCSVFile opens path and parses it with LoadCSV.
func LoadCSVFile(path string) ([]Record, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("dataset: %w", err)
	}
	defer f.Close()
	return LoadCSV(f)
}

// skipBOM consumes a leading UTF-8 byte order mark, if present.
func skipBOM(br *bufio.Reader) error {
	head, err := br.Peek(len(utf8BOM))
	if err != nil {
		if errors.Is(err, io.EOF) {
			return nil // shorter than a BOM, nothing to skip
		}
		return err
	}
	if bytes.Equal(head, utf8BOM) {
		_, err = br.Discard(len(utf8BOM))
		return err
	}
	return nil
}

// Split divides records into train and test sets. The split is stratified:
// every class contributes about testRatio of its records to the test set, so
// class proportions are preserved even on small datasets. A class with a
// single record goes entirely to the training set. The same records and seed
// always give the same result.
func Split(records []Record, testRatio float64, seed int64) (train, test []Record, err error) {
	if !(testRatio > 0 && testRatio < 1) { // also rejects NaN
		return nil, nil, fmt.Errorf("dataset: test ratio must be in (0,1), got %v", testRatio)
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
	for _, l := range labels {
		g := groups[l]
		rng.Shuffle(len(g), func(i, j int) { g[i], g[j] = g[j], g[i] })
		nTest := int(math.Round(float64(len(g)) * testRatio))
		if nTest < 1 {
			nTest = 1
		}
		if nTest > len(g)-1 { // always keep at least one record for training
			nTest = len(g) - 1
		}
		test = append(test, g[:nTest]...)
		train = append(train, g[nTest:]...)
	}
	return train, test, nil
}
