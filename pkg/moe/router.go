package moe

// router.go — Router MoE implementat de la zero.
// Logits = x @ gate.weight (F32, NE cuantizat), top-k, softmax, renormalizare forțată la sumă=1.

import (
	"errors"
	"math"
)

// Router calculează rotearea MoE pentru un vector x [hidden].
type Router struct {
	GateWeight []float32 // [hidden, num_experts], row-major: GateWeight[e*hidden + i] sau [e][i]?
	Hidden     int
	NumExperts int
	TopK       int
}

// RouterResult conține indicii experților selectați și greutățile renormalizate.
type RouterResult struct {
	ExpertIdx []int     // lungime TopK
	Weights   []float32 // lungime TopK, suma = 1
}

// Compute rotează x și returnează top-k experți + greutăți.
// gateWeight este [num_experts, hidden] (fiecare expert e are un vector de hidden logituri).
func (r *Router) Compute(x []float32) (RouterResult, error) {
	if len(x) != r.Hidden {
		return RouterResult{}, errors.New("router: dim x mismatch")
	}
	if r.NumExperts <= 0 || r.TopK <= 0 || r.TopK > r.NumExperts {
		return RouterResult{}, errors.New("router: top-k / num_experts invalid")
	}

	// logits[e] = sum_i x[i] * gateWeight[e][i]
	logits := make([]float32, r.NumExperts)
	for e := 0; e < r.NumExperts; e++ {
		var acc float32
		gw := r.GateWeight[e*r.Hidden : (e+1)*r.Hidden]
		for i := 0; i < r.Hidden; i++ {
			acc += x[i] * gw[i]
		}
		logits[e] = acc
	}

	// top-k (selectăm cei mai mari k logituri)
	type pair struct {
		idx int
		val float32
	}
	pairs := make([]pair, r.NumExperts)
	for e := 0; e < r.NumExperts; e++ {
		pairs[e] = pair{e, logits[e]}
	}
	for i := 0; i < r.TopK; i++ {
		best := i
		for j := i + 1; j < r.NumExperts; j++ {
			if pairs[j].val > pairs[best].val {
				best = j
			}
		}
		pairs[i], pairs[best] = pairs[best], pairs[i]
	}

	// softmax pe top-k
	maxV := pairs[0].val
	for i := 1; i < r.TopK; i++ {
		if pairs[i].val > maxV {
			maxV = pairs[i].val
		}
	}
	var sum float32
	weights := make([]float32, r.TopK)
	for i := 0; i < r.TopK; i++ {
		w := float32(math.Exp(float64(pairs[i].val - maxV)))
		weights[i] = w
		sum += w
	}
	if sum <= 0 {
		sum = 1
	}
	// renormalizare forțată la sumă = 1
	for i := 0; i < r.TopK; i++ {
		weights[i] /= sum
	}

	idx := make([]int, r.TopK)
	for i := 0; i < r.TopK; i++ {
		idx[i] = pairs[i].idx
	}
	return RouterResult{ExpertIdx: idx, Weights: weights}, nil
}
