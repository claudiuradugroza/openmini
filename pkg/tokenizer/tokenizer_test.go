package tokenizer

import (
	"testing"
)

func TestTokenizerRoundTrip(t *testing.T) {
	tk, err := New("testdata/vocab.json", "testdata/merges.txt", "")
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	if tk.VocabSize() != 21 {
		t.Fatalf("vocab size = %d, want 21", tk.VocabSize())
	}

	ids, err := tk.Encode("Hello, world!", false)
	if err != nil {
		t.Fatalf("Encode: %v", err)
	}

	// "Hello" -> 16, "," -> 7, " " -> 8, "world" -> 20, "!" -> 12
	want := []int{16, 7, 8, 20, 12}
	if len(ids) != len(want) {
		t.Fatalf("Encode ids = %v, want %v", ids, want)
	}
	for i := range want {
		if ids[i] != want[i] {
			t.Fatalf("ids[%d] = %d, want %d", i, ids[i], want[i])
		}
	}

	decoded, err := tk.Decode(ids)
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}
	if decoded != "Hello, world!" {
		t.Fatalf("Decode = %q, want %q", decoded, "Hello, world!")
	}
}

func TestTokenizerSpecialTokens(t *testing.T) {
	tk, err := New("testdata/vocab.json", "testdata/merges.txt", "")
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	ids, err := tk.Encode("Hello", true)
	if err != nil {
		t.Fatalf("Encode: %v", err)
	}
	// bos(1) + Hello(16) + eos(2)
	want := []int{1, 16, 2}
	if len(ids) != len(want) {
		t.Fatalf("ids = %v, want %v", ids, want)
	}
	for i := range want {
		if ids[i] != want[i] {
			t.Fatalf("ids[%d] = %d, want %d", i, ids[i], want[i])
		}
	}
}

func TestTokenizerIdOfTokenOf(t *testing.T) {
	tk, err := New("testdata/vocab.json", "testdata/merges.txt", "")
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if tk.IdOf("Hello") != 16 {
		t.Fatalf("IdOf(Hello) = %d, want 16", tk.IdOf("Hello"))
	}
	if tk.IdOf("inexistent") != -1 {
		t.Fatalf("IdOf(inexistent) = %d, want -1", tk.IdOf("inexistent"))
	}
	if tk.TokenOf(16) != "Hello" {
		t.Fatalf("TokenOf(16) = %q, want Hello", tk.TokenOf(16))
	}
}
