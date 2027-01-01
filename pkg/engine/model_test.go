package engine

import (
	"os"
	"testing"
)

func TestPrefillCapitalOfFrance(t *testing.T) {
	configPath := "../../llm/config.json"
	modelDir := "../../llm"
	vocabPath := "../../llm/vocab.json"
	mergesPath := "../../llm/merges.txt"
	if _, err := os.Stat(configPath); err != nil {
		t.Skip("model files not available")
	}
	if _, err := os.Stat(modelDir + "/model.safetensors"); err != nil {
		t.Skip("model files not available")
	}
	m, err := NewModel(configPath, modelDir, vocabPath, mergesPath)
	if err != nil {
		t.Fatal(err)
	}
	ids, err := m.Encode("The capital of France is")
	if err != nil {
		t.Fatal(err)
	}
	logits, err := m.Prefill(ids)
	if err != nil {
		t.Fatal(err)
	}
	top := 0
	for i, v := range logits {
		if v > logits[top] {
			top = i
		}
	}
	if top != 12095 {
		t.Fatalf("top token = %d (%q), want 12095 (Paris)", top, m.TokenOf(top))
	}
}