package autotune

// autotune.go — Auto-tuning la prima pornire: probează 3 configurații de
// expert_cache_mb și alege cea mai bună (tokens/sec). Fără motoare existente.

import (
	"errors"
	"fmt"
)

// Tuner probează o listă de configurații și returnează cea cu scorul maxim.
type Tuner struct {
	Candidates []int64 // valorile de expert_cache_mb de probează
}

// Benchmark funcție care rulează o scurtă generare și returnează tokens/sec.
type Benchmark func(expertCacheMB int64) (float64, error)

// Tune rulează benchmark-ul pentru fiecare candidată și returnează MB-ul optim.
func (t *Tuner) Tune(b Benchmark) (int64, error) {
	if len(t.Candidates) == 0 {
		return 0, errors.New("autotune: niciun candidát")
	}
	if b == nil {
		return 0, errors.New("autotune: benchmark nedefinit")
	}
	bestMB := t.Candidates[0]
	bestScore := -1.0
	for _, mb := range t.Candidates {
		score, err := b(mb)
		if err != nil {
			return 0, fmt.Errorf("autotune: benchmark %d MB: %w", mb, err)
		}
		if score > bestScore {
			bestScore = score
			bestMB = mb
		}
	}
	return bestMB, nil
}

// DefaultCandidates returnează 3 configurații tipice (MB).
func DefaultCandidates() []int64 {
	return []int64{256, 512, 1024}
}
