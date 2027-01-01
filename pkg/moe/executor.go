package moe

// executor.go — Construiește straturi MoE per arhitectură din greutățile
// încărcate. Suportă Qwen3-MoE, DeepSeek-V2(-Lite), Mixtral și GLM-4 AirX.

import (
	"errors"
	"fmt"
	"strconv"
	"strings"
)

// LayerSpec descrie cum să se construiască un strat MoE dintr-un set de greutăți.
type LayerSpec struct {
	Layer          int
	NumExperts     int
	ExpertsPerTok  int
	Hidden         int
	Intermediate   int
	SharedExperts  int
	GateWeightName string
	// Numele tensorilor pentru experți, cu "%d" înlocuit de ID-ul expertului.
	// Dacă gol, se presumează un tensor stachetat [num_experts, ...].
	ExpertGateName string
	ExpertUpName   string
	ExpertDownName string
	// Numele tensorilor expert shared (fără placeholder, sau cu %d pentru indexul shared).
	SharedGateName string
	SharedUpName   string
	SharedDownName string
}

// BuildMoeLayer construiește un MoeLayer dintr-un map de greutăți (nume -> []float32 F32).
func BuildMoeLayer(spec LayerSpec, weights map[string][]float32) (*MoeLayer, error) {
	router := &Router{
		GateWeight: nil,
		Hidden:     spec.Hidden,
		NumExperts: spec.NumExperts,
		TopK:       spec.ExpertsPerTok,
	}
	gw, ok := weights[spec.GateWeightName]
	if !ok {
		return nil, fmt.Errorf("executor: greutate router negăsită %s", spec.GateWeightName)
	}
	// gate weight: [num_experts, hidden]
	if len(gw) != spec.NumExperts*spec.Hidden {
		return nil, fmt.Errorf("executor: gate weight %s are %d bytes, așteptate %d",
			spec.GateWeightName, len(gw), spec.NumExperts*spec.Hidden)
	}
	router.GateWeight = gw

	experts := make([]*Expert, spec.NumExperts)
	for e := 0; e < spec.NumExperts; e++ {
		gName := spec.ExpertGateName
		uName := spec.ExpertUpName
		dName := spec.ExpertDownName
		if gName == "" || uName == "" || dName == "" {
			// Tensor stachetat [num_experts, intermediate, hidden] etc.
			// presupunem nume de tip experts.gate_proj.weight stachetat
			return nil, errors.New("executor: specifiează ExpertGate/Up/DownName sau folosește builder-ul stachetat")
		}
		gName = strings.ReplaceAll(gName, "%d", strconv.Itoa(e))
		uName = strings.ReplaceAll(uName, "%d", strconv.Itoa(e))
		dName = strings.ReplaceAll(dName, "%d", strconv.Itoa(e))
		ex, err := buildExpert(spec.Hidden, spec.Intermediate, weights, gName, uName, dName)
		if err != nil {
			return nil, err
		}
		experts[e] = ex
	}

	var shared *Expert
	if spec.SharedExperts > 0 {
		// primul expert shared (index 0); dacă sunt mai mulți, se numește cu %d
		sNames := []string{spec.SharedGateName, spec.SharedUpName, spec.SharedDownName}
		useIdx := false
		for _, n := range sNames {
			if strings.Contains(n, "%d") {
				useIdx = true
			}
		}
		if useIdx {
			sNames[0] = strings.ReplaceAll(sNames[0], "%d", "0")
			sNames[1] = strings.ReplaceAll(sNames[1], "%d", "0")
			sNames[2] = strings.ReplaceAll(sNames[2], "%d", "0")
		}
		sh, err := buildExpert(spec.Hidden, spec.Intermediate, weights, sNames[0], sNames[1], sNames[2])
		if err != nil {
			return nil, fmt.Errorf("expert shared: %w", err)
		}
		shared = sh
	}

	return &MoeLayer{
		Router:  router,
		Experts: experts,
		Shared:  shared,
	}, nil
}

// BuildMoeLayerStacked construiește un MoeLayer când experții sunt stachetați
// în un singur tensor [num_experts, intermediate, hidden] (Qwen / DeepSeek style).
func BuildMoeLayerStacked(spec LayerSpec, weights map[string][]float32) (*MoeLayer, error) {
	router := &Router{
		Hidden:     spec.Hidden,
		NumExperts: spec.NumExperts,
		TopK:       spec.ExpertsPerTok,
	}
	gw, ok := weights[spec.GateWeightName]
	if !ok {
		return nil, fmt.Errorf("executor: greutate router negăsită %s", spec.GateWeightName)
	}
	if len(gw) != spec.NumExperts*spec.Hidden {
		return nil, fmt.Errorf("executor: gate weight %s: %d != %d*%d",
			spec.GateWeightName, len(gw), spec.NumExperts, spec.Hidden)
	}
	router.GateWeight = gw

	gStack, ok := weights[spec.ExpertGateName]
	if !ok {
		return nil, fmt.Errorf("executor: tensor experți gate negăsit %s", spec.ExpertGateName)
	}
	uStack, ok := weights[spec.ExpertUpName]
	if !ok {
		return nil, fmt.Errorf("executor: tensor experți up negăsit %s", spec.ExpertUpName)
	}
	dStack, ok := weights[spec.ExpertDownName]
	if !ok {
		return nil, fmt.Errorf("executor: tensor experți down negăsit %s", spec.ExpertDownName)
	}
	perExpert := spec.Intermediate * spec.Hidden
	perDown := spec.Hidden * spec.Intermediate
	if len(gStack) != spec.NumExperts*perExpert || len(uStack) != spec.NumExperts*perExpert {
		return nil, errors.New("expert: stachetat gate/up dim mismatch")
	}
	if len(dStack) != spec.NumExperts*perDown {
		return nil, errors.New("expert: stachetat down dim mismatch")
	}

	experts := make([]*Expert, spec.NumExperts)
	for e := 0; e < spec.NumExperts; e++ {
		base := e * perExpert
		baseDown := e * perDown
		experts[e] = &Expert{
			GateW:        gStack[base : base+perExpert],
			UpW:          uStack[base : base+perExpert],
			DownW:        dStack[baseDown : baseDown+perDown],
			Hidden:       spec.Hidden,
			Intermediate: spec.Intermediate,
		}
	}

	var shared *Expert
	if spec.SharedExperts > 0 {
		// shared expert: se presupune un singur set de greutăți [intermediate, hidden] etc.
		sh, err := buildExpert(spec.Hidden, spec.Intermediate, weights,
			spec.SharedGateName, spec.SharedUpName, spec.SharedDownName)
		if err != nil {
			return nil, fmt.Errorf("expert shared: %w", err)
		}
		shared = sh
	}

	return &MoeLayer{
		Router:  router,
		Experts: experts,
		Shared:  shared,
	}, nil
}

func buildExpert(hidden, intermediate int, weights map[string][]float32,
	gName, uName, dName string) (*Expert, error) {
	g, ok := weights[gName]
	if !ok {
		return nil, fmt.Errorf("greutate gate negăsită %s", gName)
	}
	u, ok := weights[uName]
	if !ok {
		return nil, fmt.Errorf("greutate up negăsită %s", uName)
	}
	d, ok := weights[dName]
	if !ok {
		return nil, fmt.Errorf("greutate down negăsită %s", dName)
	}
	if len(g) != intermediate*hidden || len(u) != intermediate*hidden {
		return nil, fmt.Errorf("gate/up dim mismatch: %d/%d vs %d*%d", len(g), len(u), intermediate, hidden)
	}
	if len(d) != hidden*intermediate {
		return nil, fmt.Errorf("down dim mismatch: %d vs %d*%d", len(d), hidden, intermediate)
	}
	return &Expert{
		GateW:        g,
		UpW:          u,
		DownW:        d,
		Hidden:       hidden,
		Intermediate: intermediate,
	}, nil
}
