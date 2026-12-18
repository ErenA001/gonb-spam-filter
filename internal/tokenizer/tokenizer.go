// Package tokenizer turns raw text into a bag of normalized tokens.
//
// Decisions made here directly affect model quality, so they are kept
// small and explicit: lowercase, split on every non letter/digit rune,
// drop very short tokens and a tiny stop-word list.
package tokenizer

import (
	"strings"
	"unicode"
	"unicode/utf8"
)

// MinTokenLen is the minimum number of runes a token must have to be kept.
const MinTokenLen = 2

// defaultStopWords is a deliberately tiny English + Turkish list. Words that
// are strong spam signals ("you", "your", "now") are intentionally absent.
var defaultStopWords = []string{
	// English
	"the", "an", "and", "or", "to", "of", "in", "is", "are", "be",
	"for", "on", "at", "it", "this", "that", "with",
	// Turkish
	"ve", "bir", "bu", "şu", "da", "de", "ile", "için", "ama", "ki",
	"mi", "mı", "mu", "mü",
}

// Tokenizer splits text into tokens. The zero value is not usable; create
// one with New or Default. A Tokenizer is immutable and safe for concurrent use.
type Tokenizer struct {
	stop map[string]struct{}
}

// New returns a Tokenizer that removes the given stop words. Stop words are
// normalized (lowercased) the same way as input text.
func New(stopWords []string) *Tokenizer {
	set := make(map[string]struct{}, len(stopWords))
	for _, w := range stopWords {
		set[normalize(w)] = struct{}{}
	}
	return &Tokenizer{stop: set}
}

// Default returns a Tokenizer with the built-in English/Turkish stop words.
func Default() *Tokenizer {
	return New(defaultStopWords)
}

// Tokenize lowercases text, splits it on every rune that is not a letter,
// digit or combining mark, and drops short tokens and stop words.
// The order of tokens is preserved and duplicates are kept (bag of words).
func (t *Tokenizer) Tokenize(text string) []string {
	fields := strings.FieldsFunc(normalize(text), isSeparator)
	tokens := make([]string, 0, len(fields))
	for _, f := range fields {
		if utf8.RuneCountInString(f) < MinTokenLen {
			continue
		}
		if _, isStop := t.stop[f]; isStop {
			continue
		}
		tokens = append(tokens, f)
	}
	return tokens
}

// isSeparator reports whether r separates tokens.
func isSeparator(r rune) bool {
	return !unicode.IsLetter(r) && !unicode.IsDigit(r) && !unicode.IsMark(r)
}

// lowerRune lowercases r. Turkish dotted capital İ is folded to plain 'i'
// (the default mapping would leave it as a letter followed by a combining dot
// in some environments). Plain 'I' also becomes 'i': one consistent folding
// matters more than linguistic exactness for a mixed English/Turkish corpus.
func lowerRune(r rune) rune {
	if r == 'İ' {
		return 'i'
	}
	return unicode.ToLower(r)
}

// normalize lowercases s rune by rune.
func normalize(s string) string {
	return strings.Map(lowerRune, s)
}
