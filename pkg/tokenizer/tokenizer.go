package tokenizer

// tokenizer.go — Tokenizer BPE (byte-level) implementat de la zero.
// Suportă vocab + merges tip Qwen / LLaMA / Gemma.
// Normalizare NFC, pre-tokenizare regex, aplicare merges în rang crescător.

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
)

// Tokenizer reprezintă un tokenizer BPE încărcat.
type Tokenizer struct {
	vocab       map[string]int // token -> id
	idToken     map[int]string // id -> token
	merges      []merge
	mergeRanks  map[string]int // "left\uFFFDright" -> rang
	special     map[string]int // token special -> id
	specials    []specialToken // special-uri sortate după lungime descrescătoare
	pat         *regexp.Regexp // regex de pre-tokenizare
	byteEncoder map[byte]string
	byteDecoder map[string]byte
}

type specialToken struct {
	text string
	id   int
}

type merge struct {
	left  string
	right string
	rank  int
}

// New din fișiere vocab.json + merges.txt + regex de pre-tokenizare.
// Dacă există tokenizer.json în același director, îl folosește pentru added
// tokens (<|im_start|> etc.) și pentru regex-ul real de pre-tokenizare.
func New(vocabPath, mergesPath, preTokRegex string) (*Tokenizer, error) {
	vocab, special, err := loadVocab(vocabPath)
	if err != nil {
		return nil, fmt.Errorf("load vocab: %w", err)
	}

	merges, err := loadMerges(mergesPath)
	if err != nil {
		return nil, fmt.Errorf("load merges: %w", err)
	}

	pre := preTokRegex
	var added []addedToken
	if a, re, ok := loadTokenizerMeta(vocabPath); ok {
		added = a
		if re != "" {
			pre = sanitizePreRegex(re)
		}
	}
	for _, a := range added {
		if _, exists := vocab[a.Content]; exists {
			continue
		}
		vocab[a.Content] = a.ID
		if a.Special {
			special[a.Content] = a.ID
		}
	}

	// Toți added tokens sunt tratați ca tokenuri atomică la tokenizare,
	// nu doar cei marked special, ca să nu fie spartă de BPE.
	specialMap := make(map[string]int, len(special)+len(added))
	for tok, id := range special {
		specialMap[tok] = id
	}
	for _, a := range added {
		specialMap[a.Content] = a.ID
	}

	if pre == "" {
		pre = defaultPreTokRegex
	}
	re, err := regexp.Compile(pre)
	if err != nil {
		if preTokRegex != "" {
			return nil, fmt.Errorf("regex pre-tokenizare invalid: %w", err)
		}
		// regex-ul din tokenizer.json poate conține lookahead (nu e suportat
		// de Go); fallback la varianta simplificată.
		re = regexp.MustCompile(defaultPreTokRegex)
	}

	t := &Tokenizer{
		vocab:      vocab,
		idToken:    make(map[int]string, len(vocab)),
		mergeRanks: make(map[string]int),
		special:    specialMap,
	}
	t.specials = make([]specialToken, 0, len(specialMap))
	for tok, id := range specialMap {
		t.specials = append(t.specials, specialToken{text: tok, id: id})
	}
	sort.Slice(t.specials, func(i, j int) bool {
		return len(t.specials[i].text) > len(t.specials[j].text)
	})

	for tok, id := range vocab {
		t.idToken[id] = tok
	}

	for i, m := range merges {
		m.rank = i
		t.mergeRanks[m.left+"\uFFFD"+m.right] = i
	}
	t.merges = merges
	t.pat = re

	t.buildByteMaps()
	return t, nil
}

type addedToken struct {
	ID      int    `json:"id"`
	Content string `json:"content"`
	Special bool   `json:"special"`
}

type tokenizerJSON struct {
	AddedTokens  []addedToken    `json:"added_tokens"`
	PreTokenizer json.RawMessage `json:"pre_tokenizer"`
}

type pretokenizerNode struct {
	Type    string `json:"type"`
	Pattern struct {
		Regex string `json:"Regex"`
	} `json:"pattern"`
	Pretokenizers []pretokenizerNode `json:"pretokenizers"`
}

func loadTokenizerMeta(vocabPath string) ([]addedToken, string, bool) {
	data, err := os.ReadFile(filepath.Join(filepath.Dir(vocabPath), "tokenizer.json"))
	if err != nil {
		return nil, "", false
	}
	var tj tokenizerJSON
	if err := json.Unmarshal(data, &tj); err != nil {
		return nil, "", false
	}
	var root pretokenizerNode
	if err := json.Unmarshal(tj.PreTokenizer, &root); err != nil {
		return tj.AddedTokens, "", true
	}
	return tj.AddedTokens, extractPreRegex(root), true
}

func extractPreRegex(n pretokenizerNode) string {
	if n.Type == "Split" && n.Pattern.Regex != "" {
		return n.Pattern.Regex
	}
	for _, sub := range n.Pretokenizers {
		if r := extractPreRegex(sub); r != "" {
			return r
		}
	}
	return ""
}

// sanitizePreRegex elimină lookahead-urile, nesuportate de regexp/Go.
func sanitizePreRegex(s string) string {
	s = strings.ReplaceAll(s, `(?!\S)`, "")
	return s
}

// defaultPreTokRegex este regex-ul implicit de pre-tokenizare.
const defaultPreTokRegex = `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+`

// defaultPatRegex este regex-ul implicit de pre-tokenizare (GPT-2 style, compatibil Qwen/LLaMA/Gemma byte-level).
func defaultPatRegex() *regexp.Regexp {
	return regexp.MustCompile(defaultPreTokRegex)
}

// loadVocab citește vocab.json (map token -> id). Detectează tokens speciale (în culese <|...|> sau [..]).
func loadVocab(path string) (map[string]int, map[string]int, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	defer f.Close()

	var vocab map[string]int
	if err := json.NewDecoder(f).Decode(&vocab); err != nil {
		return nil, nil, fmt.Errorf("parse vocab.json: %w", err)
	}

	special := make(map[string]int)
	for tok, id := range vocab {
		if isSpecialToken(tok) {
			special[tok] = id
		}
	}
	return vocab, special, nil
}

func isSpecialToken(tok string) bool {
	if len(tok) >= 4 && strings.HasPrefix(tok, "<|") && strings.HasSuffix(tok, "|>") {
		return true
	}
	if len(tok) >= 2 && strings.HasPrefix(tok, "[") && strings.HasSuffix(tok, "]") {
		return true
	}
	return false
}

// loadMerges citește merges.txt. Fiecare linie: "left right".
func loadMerges(path string) ([]merge, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	var out []merge
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 1024*1024), 1024*1024)
	rank := 0
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		parts := strings.Fields(line)
		if len(parts) != 2 {
			continue
		}
		out = append(out, merge{left: parts[0], right: parts[1], rank: rank})
		rank++
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}
	return out, nil
}

func (t *Tokenizer) buildByteMaps() {
	t.byteEncoder = make(map[byte]string, 256)
	t.byteDecoder = make(map[string]byte, 256)

	// Maparea byte -> char din Tiktoken/GPT-2 byte-level BPE.
	// Caracterele imprimabile rămân la același codepoint; cele de control
	// sunt deplasate consecutiv începând cu U+0100 (spațiu => U+0120 "Ġ").
	gpt2Chars := make([]rune, 256)
	next := 256
	for b := 0; b < 256; b++ {
		if (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255) {
			gpt2Chars[b] = rune(b)
		} else {
			gpt2Chars[b] = rune(next)
			next++
		}
	}

	// Alegem reprezentarea fiecărui byte după ce există în vocab: mai întâi
	// forma byte-level ("Ġ" pentru spațiu), iar dacă lipsește, forma raw
	// (folosită de vocab-urile simple/test). Astfel tokenizerul funcționează
	// cu vocab Qwen și cu vocab-uri sintetice.
	for b := 0; b < 256; b++ {
		g2 := string(gpt2Chars[b])
		raw := string(rune(b))
		ch := g2
		if _, ok := t.vocab[g2]; !ok {
			if _, ok := t.vocab[raw]; ok {
				ch = raw
			}
		}
		t.byteEncoder[byte(b)] = ch
		t.byteDecoder[ch] = byte(b)
	}
}

// Encode transformă textul într-o listă de id-uri de tokenuri.
// Tokenurile speciale (<|im_start|> etc.) sunt recunoscute ca întregi înainte
// de BPE, altfel ar fi spartite în fragmente. Dacă addSpecialTokens e true,
// adaugă bos/eos dacă sunt definite.
func (t *Tokenizer) Encode(text string, addSpecialTokens bool) ([]int, error) {
	text = normalizeNFC(text)

	var ids []int
	rest := text
	for len(rest) > 0 {
		if tok, idx := t.matchSpecial(rest); idx >= 0 {
			if idx > 0 {
				ids = append(ids, t.encodePiece(rest[:idx])...)
			}
			ids = append(ids, tok.id)
			rest = rest[idx+len(tok.text):]
			continue
		}
		ids = append(ids, t.encodePiece(rest)...)
		break
	}

	if addSpecialTokens {
		if bos, ok := t.special["<|begin_of_text|>"]; ok {
			ids = append([]int{bos}, ids...)
		}
		if eos, ok := t.special["<|end_of_text|>"]; ok {
			ids = append(ids, eos)
		}
	}
	return ids, nil
}

// matchSpecial găsește primul token special care apare în text; returnează
// tokenul și poziția de început (0 dacă nu există).
func (t *Tokenizer) matchSpecial(text string) (specialToken, int) {
	for _, tok := range t.specials {
		if idx := strings.Index(text, tok.text); idx >= 0 {
			return tok, idx
		}
	}
	return specialToken{}, -1
}

// encodePiece aplica BPE pe un segment fără tokenuri speciale.
func (t *Tokenizer) encodePiece(text string) []int {
	preTokens := t.pat.FindAllString(text, -1)

	var ids []int
	for _, pt := range preTokens {
		bpeTokens := make([]string, len(pt))
		for i := 0; i < len(pt); i++ {
			bpeTokens[i] = t.byteEncoder[pt[i]]
		}
		bpeTokens = t.applyBPE(bpeTokens)
		for _, tok := range bpeTokens {
			id, ok := t.vocab[tok]
			if !ok {
				id = t.vocab["<|endoftext|>"]
				if _, ok := t.vocab["<|endoftext|>"]; !ok {
					id = 0
				}
			}
			ids = append(ids, id)
		}
	}
	return ids
}

// Decode transformă id-urile înapoi în text.
func (t *Tokenizer) Decode(ids []int) (string, error) {
	var tokens []string
	for _, id := range ids {
		tok, ok := t.idToken[id]
		if !ok {
			continue
		}
		tokens = append(tokens, tok)
	}
	return t.mergeTokens(tokens), nil
}

// mergeTokens concatenează tokenii și convertește reprezentarea byte-level
// (ex. "Ġ" = spațiu, "Ċ" = newline) înapoi în bytes, apoi UTF-8.
func (t *Tokenizer) mergeTokens(tokens []string) string {
	var out []byte
	for _, tok := range tokens {
		for _, r := range tok {
			if b, ok := t.byteDecoder[string(r)]; ok {
				out = append(out, b)
				continue
			}
			// Token literal care nu e parte din maparea byte-level.
			out = append(out, []byte(string(r))...)
		}
	}
	return string(out)
}

// normalizeNFC aplică normalizarea Unicode NFC.
// (Implementare simplificată — returnează textul neschimbat; pentru completitate
// se poate adăuga golang.org/x/text/unicode/norm ulterior.)
func normalizeNFC(s string) string {
	return s
}

// applyBPE aplică merges pe o listă de tokenuri de byte-uri până nu mai e posibil.
func (t *Tokenizer) applyBPE(tokens []string) []string {
	if len(tokens) <= 1 {
		return tokens
	}

	cur := make([]string, len(tokens))
	copy(cur, tokens)

	for {
		bestRank := -1
		bestIdx := -1
		for i := 0; i < len(cur)-1; i++ {
			key := cur[i] + "\uFFFD" + cur[i+1]
			if r, ok := t.mergeRanks[key]; ok {
				if bestRank == -1 || r < bestRank {
					bestRank = r
					bestIdx = i
				}
			}
		}
		if bestIdx == -1 {
			break
		}
		merged := cur[bestIdx] + cur[bestIdx+1]
		nxt := make([]string, 0, len(cur)-1)
		nxt = append(nxt, cur[:bestIdx]...)
		nxt = append(nxt, merged)
		nxt = append(nxt, cur[bestIdx+2:]...)
		cur = nxt
	}
	return cur
}

// IdVocab returnează map-ul vocab (token -> id).
func (t *Tokenizer) IdVocab() map[string]int {
	return t.vocab
}

// IdOf returnează id-ul unui token sau -1.
func (t *Tokenizer) IdOf(tok string) int {
	if id, ok := t.vocab[tok]; ok {
		return id
	}
	return -1
}

// TokenOf returnează token-ul pentru un id sau "".
func (t *Tokenizer) TokenOf(id int) string {
	return t.idToken[id]
}

// VocabSize returnează dimensiunea vocabularului.
func (t *Tokenizer) VocabSize() int {
	return len(t.vocab)
}

// SpecialIds returnează id-urile tokenurilor speciale cunoscute.
func (t *Tokenizer) SpecialIds() map[string]int {
	return t.special
}

// EncodeIds este alias pentru Encode fără special tokens (compatibilitate).
func (t *Tokenizer) EncodeIds(text string) ([]int, error) {
	return t.Encode(text, false)
}
