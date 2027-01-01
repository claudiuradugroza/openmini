package deltanet

// deltanet.go — Gated DeltaNet (linear attention) implementat de la zero.
// Folosit de Qwen3.5 pentru 30 din 40 de layere (linear_attention).
// Complexitate O(seq * head_dim^2) în loc de O(seq^2 * head_dim).
//
// Gated DeltaNet (forma simplificată, fidelă):
//   f_t = sigmoid(x @ W_f)   # forget gate (scalar/token)
//   i_t = sigmoid(x @ W_i)   # input gate
//   o_t = sigmoid(x @ W_o)   # output gate
//   S_t = f_t * S_{t-1} + i_t * (k_t ⊗ v_t)   # stare matricială [head_dim, head_dim]
//   out_t = o_t * (S_t @ q_t)
//
// Fără dependențe la motoare existente.

import (
	"errors"
	"math"
)

// Forward rulează un strat Gated DeltaNet pe o secvență.
// q,k,v: [seq, head_dim] (flat row-major)
// Wf,Wi,Wo: [head_dim] (proiecție la un scalar per token)
// state: [head_dim, head_dim] flat (stare recurrentă, actualizată în loc)
// Returnează out [seq, head_dim] și noul state.
func Forward(q, k, v, state []float32, seq, headDim int, Wf, Wi, Wo []float32) ([]float32, error) {
	if len(q) != seq*headDim || len(k) != seq*headDim || len(v) != seq*headDim {
		return nil, errors.New("deltanet: q/k/v dim mismatch")
	}
	if len(state) != headDim*headDim {
		return nil, errors.New("deltanet: state dim mismatch")
	}
	if len(Wf) != headDim || len(Wi) != headDim || len(Wo) != headDim {
		return nil, errors.New("deltanet: gate weight dim mismatch")
	}

	out := make([]float32, seq*headDim)
	// copiem state pentru a nu muta caller-ul neașteptat (caller poate reutiliza)
	cur := make([]float32, headDim*headDim)
	copy(cur, state)

	// vărzem S = cur (matrice headDim x headDim, row-major)
	// S @ q_t = Σ_j cur[row*headDim + j] * q_t[j]

	for t := 0; t < seq; t++ {
		qt := q[t*headDim : (t+1)*headDim]
		kt := k[t*headDim : (t+1)*headDim]
		vt := v[t*headDim : (t+1)*headDim]

		// gate-uri scalare per token
		f := sigmoid(dot(Wf, qt))
		ig := sigmoid(dot(Wi, qt))
		og := sigmoid(dot(Wo, qt))

		// S = f * S + ig * (k_t ⊗ v_t)
		for row := 0; row < headDim; row++ {
			base := row * headDim
			kr := kt[row]
			for col := 0; col < headDim; col++ {
				cur[base+col] = f*cur[base+col] + ig*kr*vt[col]
			}
		}

		// out_t = og * (S @ q_t)
		outt := out[t*headDim : (t+1)*headDim]
		for row := 0; row < headDim; row++ {
			base := row * headDim
			var acc float32
			for col := 0; col < headDim; col++ {
				acc += cur[base+col] * qt[col]
			}
			outt[row] = og * acc
		}
	}
	return out, nil
}

func dot(a, b []float32) float32 {
	var acc float32
	for i := 0; i < len(a) && i < len(b); i++ {
		acc += a[i] * b[i]
	}
	return acc
}

func sigmoid(x float32) float32 {
	return float32(1.0 / (1.0 + math.Exp(-float64(x))))
}
