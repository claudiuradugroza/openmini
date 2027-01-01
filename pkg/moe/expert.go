package moe

// expert.go — Execuție expert MoE implementată de la zero.
// expert_out = swiglu(x @ W_gate, x @ W_up) @ W_down
//              = silu(x @ W_gate) * (x @ W_up) @ W_down

import (
	"errors"
	"math"
)

// Expert reprezintă un expert MoE (greutățile pentru un singur expert).
type Expert struct {
	GateW        []float32 // [intermediate, hidden]
	UpW          []float32 // [intermediate, hidden]
	DownW        []float32 // [hidden, intermediate]
	Hidden       int
	Intermediate int
}

// Forward calculează ieșirea expertului pentru x [hidden].
func (e *Expert) Forward(x []float32) ([]float32, error) {
	if len(x) != e.Hidden {
		return nil, errors.New("expert: dim x mismatch")
	}
	if len(e.GateW) != e.Intermediate*e.Hidden || len(e.UpW) != e.Intermediate*e.Hidden {
		return nil, errors.New("expert: gate/up dim mismatch")
	}
	if len(e.DownW) != e.Hidden*e.Intermediate {
		return nil, errors.New("expert: down dim mismatch")
	}

	inter := e.Intermediate
	hidden := e.Hidden

	// gate_in[j] = sum_i x[i] * GateW[j][i]
	gateIn := make([]float32, inter)
	upIn := make([]float32, inter)
	for j := 0; j < inter; j++ {
		var accG, accU float32
		gw := e.GateW[j*hidden:]
		uw := e.UpW[j*hidden:]
		for i := 0; i < hidden; i++ {
			accG += x[i] * gw[i]
			accU += x[i] * uw[i]
		}
		gateIn[j] = accG
		upIn[j] = accU
	}

	// act[j] = silu(gateIn[j]) * upIn[j]
	act := make([]float32, inter)
	for j := 0; j < inter; j++ {
		act[j] = silu(gateIn[j]) * upIn[j]
	}

	// out[i] = sum_j act[j] * DownW[i][j]
	out := make([]float32, hidden)
	for i := 0; i < hidden; i++ {
		var acc float32
		dw := e.DownW[i*inter:]
		for j := 0; j < inter; j++ {
			acc += act[j] * dw[j]
		}
		out[i] = acc
	}
	return out, nil
}

func silu(x float32) float32 {
	return float32(float64(x) / (1.0 + math.Exp(-float64(x))))
}

// MoeLayer execuță un strat MoE: output = shared_expert(x) + sum_e w_e * expert_e(x).
// Dacă sharedExperts == 0, nu există expert shared.
type MoeLayer struct {
	Router  *Router
	Experts []*Expert // lungime NumExperts
	Shared  *Expert   // opțional
	Weights []float32 // greutăți router (reutilizate)
}

func (l *MoeLayer) Forward(x []float32) ([]float32, error) {
	res, err := l.Router.Compute(x)
	if err != nil {
		return nil, err
	}

	// acumulație: shared (dacă există) + experți ponderați
	var acc []float32
	if l.Shared != nil {
		sh, err := l.Shared.Forward(x)
		if err != nil {
			return nil, err
		}
		acc = make([]float32, len(sh))
		copy(acc, sh)
	} else {
		acc = make([]float32, l.Router.Hidden)
	}

	for k, eIdx := range res.ExpertIdx {
		expert := l.Experts[eIdx]
		out, err := expert.Forward(x)
		if err != nil {
			return nil, err
		}
		w := res.Weights[k]
		for i := 0; i < len(out); i++ {
			acc[i] += w * out[i]
		}
	}
	return acc, nil
}
