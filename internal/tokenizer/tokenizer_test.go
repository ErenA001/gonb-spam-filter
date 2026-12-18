package tokenizer

import (
	"slices"
	"testing"
)

func TestTokenize(t *testing.T) {
	tests := []struct {
		name  string
		input string
		want  []string
	}{
		{"lowercase and punctuation", "Hello, World!", []string{"hello", "world"}},
		{"english stop words", "The cat and the hat", []string{"cat", "hat"}},
		{"turkish dotted capital and apostrophe", "İstanbul'da ÇOK güzel", []string{"istanbul", "çok", "güzel"}},
		{"turkish letters", "ŞÜPHE ışık", []string{"şüphe", "ışık"}},
		{"turkish accented words", "Ücretsiz hediye", []string{"ücretsiz", "hediye"}},
		{"digits are kept", "FREE!!! Win $1000 now", []string{"free", "win", "1000", "now"}},
		{"single runes dropped", "a b cd", []string{"cd"}},
		{"plain I folds to i", "ISPARTA", []string{"isparta"}},
		{"url splits", "http://spam.example.com/x?id=42", []string{"http", "spam", "example", "com", "id", "42"}},
		{"whitespace kinds", "tab\tand\nnewline", []string{"tab", "newline"}},
		{"empty input", "", []string{}},
		{"only punctuation", "!!! ???", []string{}},
	}
	tok := Default()
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := tok.Tokenize(tc.input)
			if !slices.Equal(got, tc.want) {
				t.Errorf("Tokenize(%q) = %q, want %q", tc.input, got, tc.want)
			}
		})
	}
}

func TestCustomStopWords(t *testing.T) {
	tok := New([]string{"Foo"}) // stop words are normalized too
	got := tok.Tokenize("FOO bar the")
	want := []string{"bar", "the"} // "the" is not a stop word for this tokenizer
	if !slices.Equal(got, want) {
		t.Errorf("Tokenize() = %q, want %q", got, want)
	}
}

func TestTokenizeKeepsDuplicates(t *testing.T) {
	got := Default().Tokenize("free free FREE")
	want := []string{"free", "free", "free"}
	if !slices.Equal(got, want) {
		t.Errorf("Tokenize() = %q, want %q", got, want)
	}
}
