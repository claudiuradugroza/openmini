package sampling

// sampling.go — Strategii de eșantionare implementate de la zero.
// Temperatură, top-k, top-p (nucleus), penalizare repetiție.

import (
	"math"
	"math/rand"
)

// Config parametrează eșantionarea.
type Config struct {
	Temperature       float64
	TopK              int
	TopP              float64
	RepetitionPenalty float64
	Seed              int64
}

// Sampler eșantionează un token din logiți.
type Sampler struct {
	cfg Config
	rng *rand.Rand
}

func New(cfg Config) *Sampler {
	seed := cfg.Seed
	if seed == 0 {
		seed = 42
	}
	return &Sampler{cfg: cfg, rng: rand.New(rand.NewSource(seed))}
}

// Select returnează id-ul tokenului ales.
func (s *Sampler) Select(logits []float32, used []int) int {
	vocab := len(logits)
	scores := make([]float64, vocab)
	for i, v := range logits {
		scores[i] = float64(v)
	}

	// Penalizare repetiție
	if s.cfg.RepetitionPenalty > 1.0 && len(used) > 0 {
		seen := make(map[int]bool)
		for _, t := range used {
			if t >= 0 && t < vocab {
				seen[t] = true
			}
		}
		for t := range seen {
			if scores[t] > 0 {
				scores[t] /= s.cfg.RepetitionPenalty
			} else {
				scores[t] *= s.cfg.RepetitionPenalty
			}
		}
	}

	// Temperatura
	if s.cfg.Temperature <= 0 {
		// greedy / argmax
		best := 0
		for i := 1; i < vocab; i++ {
			if scores[i] > scores[best] {
				best = i
			}
		}
		return best
	}
	for i := range scores {
		scores[i] /= s.cfg.Temperature
	}

	// Top-k
	if s.cfg.TopK > 0 && s.cfg.TopK < vocab {
		type pair struct {
			idx int
			val float64
		}
		pairs := make([]pair, vocab)
		for i := range scores {
			pairs[i] = pair{i, scores[i]}
		}
		for i := 0; i < s.cfg.TopK; i++ {
			best := i
			for j := i + 1; j < vocab; j++ {
				if pairs[j].val > pairs[best].val {
					best = j
				}
			}
			pairs[i], pairs[best] = pairs[best], pairs[i]
		}
		for i := s.cfg.TopK; i < vocab; i++ {
			scores[pairs[i].idx] = -1e9
		}
	}

	// Softmax
	maxS := scores[0]
	for _, v := range scores {
		if v > maxS {
			maxS = v
		}
	}
	var sum float64
	for i := range scores {
		scores[i] = math.Exp(scores[i] - maxS)
		sum += scores[i]
	}
	if sum <= 0 {
		sum = 1
	}
	for i := range scores {
		scores[i] /= sum
	}

	// Top-p (nucleus)
	if s.cfg.TopP > 0 && s.cfg.TopP < 1.0 {
		type pair struct {
			idx int
			val float64
		}
		pairs := make([]pair, vocab)
		for i := range scores {
			pairs[i] = pair{i, scores[i]}
		}
		for i := 0; i < vocab; i++ {
			best := i
			for j := i + 1; j < vocab; j++ {
				if pairs[j].val > pairs[best].val {
					best = j
				}
			}
			pairs[i], pairs[best] = pairs[best], pairs[i]
		}
		var cum float64
		cutoff := vocab
		for i, p := range pairs {
			cum += p.val
			if cum > s.cfg.TopP {
				cutoff = i + 1
				break
			}
		}
		for i := cutoff; i < vocab; i++ {
			scores[pairs[i].idx] = 0
		}
		sum = 0
		for _, v := range scores {
			sum += v
		}
		if sum <= 0 {
			sum = 1
		}
		for i := range scores {
			scores[i] /= sum
		}
	}

	// Eșantionare categorică
	r := s.rng.Float64()
	var cum float64
	for i, v := range scores {
		cum += v
		if r < cum {
			return i
		}
	}
	return vocab - 1
}
