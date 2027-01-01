package speculative

// speculative.go — Speculative decoding opțional (draft model + target model).
// Draft-ul (ex: Qwen3-0.6B) generează K candidați rapid; target-ul verifică
// și acceptă cele care potrivesc. Fără motoare existente.

import (
	"errors"
	"fmt"

	"openmini/pkg/engine"
	"openmini/pkg/sampling"
)

// SpeculativeDecoder rulează decodare speculative.
type SpeculativeDecoder struct {
	Target *engine.Model
	Draft  *engine.Model
	K      int // număr candidați draft
}

// New creează un decodator speculative.
func New(target, draft *engine.Model, k int) *SpeculativeDecoder {
	return &SpeculativeDecoder{Target: target, Draft: draft, K: k}
}

// Generate rulează prefill pe prompt, apoi decode speculative.
func (sd *SpeculativeDecoder) Generate(prompt string, maxNewTokens int,
	temperature float64) ([]int, string, error) {
	if sd.Target == nil || sd.Draft == nil {
		return nil, "", errors.New("speculative: target și draft obligatorii")
	}

	ids, err := sd.Target.Encode(prompt)
	if err != nil {
		return nil, "", err
	}
	if len(ids) == 0 {
		ids = append(ids, sd.Target.IDOf("<|endoftext|>"))
	}
	generated := make([]int, 0, maxNewTokens)

	for len(generated) < maxNewTokens {
		// 1. Draft generează K candidați (greedy, temperatura 0) de la curent
		cur := append([]int{}, ids...)
		cur = append(cur, generated...)
		cand := make([]int, 0, sd.K)
		for i := 0; i < sd.K; i++ {
			logits, err := sd.Draft.Prefill(cur)
			if err != nil {
				return nil, "", fmt.Errorf("draft forward: %w", err)
			}
			next := argmax(logits)
			cand = append(cand, next)
			cur = append(cur, next)
		}

		// 2. Target verifică candidații unul câte unul
		verifySeq := append([]int{}, ids...)
		verifySeq = append(verifySeq, generated...)
		accepted := 0
		mismatch := false
		for i, c := range cand {
			seq := append([]int{}, verifySeq...)
			seq = append(seq, cand[:i+1]...)
			logits, err := sd.Target.Prefill(seq)
			if err != nil {
				return nil, "", fmt.Errorf("target forward: %w", err)
			}
			if argmax(logits) == c {
				accepted++
				generated = append(generated, c)
				verifySeq = append(verifySeq, c)
			} else {
				// resampling de la target în poziția de eșec
				next := sampling.New(sampling.Config{Temperature: temperature}).Select(logits, verifySeq)
				generated = append(generated, next)
				mismatch = true
				break
			}
		}
		// Toți candidați acceptați → generăm un token nou de la target
		if accepted == sd.K && !mismatch {
			seq := append([]int{}, verifySeq...)
			logits, err := sd.Target.Prefill(seq)
			if err != nil {
				return nil, "", fmt.Errorf("target forward tail: %w", err)
			}
			next := sampling.New(sampling.Config{Temperature: temperature}).Select(logits, verifySeq)
			generated = append(generated, next)
		}

		if len(generated) >= maxNewTokens {
			break
		}
		if containsEOS(generated, sd.Target) {
			break
		}
	}

	decoded, err := sd.Target.Decode(generated)
	if err != nil {
		return nil, "", err
	}
	return generated, decoded, nil
}

func argmax(logits []float32) int {
	best := 0
	for i := 1; i < len(logits); i++ {
		if logits[i] > logits[best] {
			best = i
		}
	}
	return best
}

func containsEOS(ids []int, m *engine.Model) bool {
	eos := m.IDOf("<|endoftext|>")
	for _, t := range ids {
		if t == eos {
			return true
		}
	}
	return false
}
