package engine

// model.go — Executor transformer dense (end-to-end) pentru Qwen3-0.6B și
// modele dense similare. Implementat de la zero, fără motoare existente.
//
// Flux forward:
//   Prefill(tokens): procesează întregul prompt, umplere KV cache, logits pentru
//     ultima poziție.
//   ForwardOne(token): procesează un singur token folosind KV cache-ul,
//     returnează logits pentru quel token.
//   Generate: prefill o singură dată, apoi ForwardOne per token nou.
//
// Suportă GQA (num_key_value_heads < num_attention_heads), RoPE (GPT-NeoX style),
// RMSNorm, MLP SwiGLU, tied embeddings.

import (
	"fmt"
	"math"
	"math/rand"

	"openmini/pkg/kernels"
	"openmini/pkg/loader"
	"openmini/pkg/moe"
	"openmini/pkg/tokenizer"
)

// Model este un model LLM încărcat (greutăți + config + tokenizer).
type Model struct {
	cfg      *Config
	tok      *tokenizer.Tokenizer
	weights  map[string][]float32
	kvCaches []*KVCacheF32 // unul per layer (atenție)
	rng      *rand.Rand

	// Special tokens citite din config
	BOSId int
	EOSId int

	// MoE: unul per layer (nil pentru dense), cache global și setări de streaming
	moeLayers  []*moe.MoeLayer // indexat după layer
	moeCache   *moe.ExpertCache
	moeEnabled bool
}

// KVCacheF32 stochează cheile și valorile pentru un strat de atenție (F32).
// Layout: [seq, num_kv_heads, head_dim] flat, row-major.
type KVCacheF32 struct {
	kData      []float32
	vData      []float32
	seq        int
	cap        int
	headDim    int
	numKVHeads int
}

func newKVCacheF32(numKVHeads, headDim, cap int) *KVCacheF32 {
	return &KVCacheF32{
		headDim:    headDim,
		numKVHeads: numKVHeads,
		cap:        cap,
		kData:      make([]float32, 0, cap*numKVHeads*headDim),
		vData:      make([]float32, 0, cap*numKVHeads*headDim),
	}
}

// Append adaugă k și v pentru `n` tokeni.
// k/v au layout [n, num_kv_heads, head_dim] flat.
func (c *KVCacheF32) Append(k, v []float32, n int) {
	perTok := c.numKVHeads * c.headDim
	c.kData = append(c.kData, k[:n*perTok]...)
	c.vData = append(c.vData, v[:n*perTok]...)
	c.seq += n
}

// Reset curăță cache-ul.
func (c *KVCacheF32) Reset() {
	c.kData = c.kData[:0]
	c.vData = c.vData[:0]
	c.seq = 0
}

// NewModel carregă config.json + toate .safetensors dintr-un director și tokenizerul.
func NewModel(configPath, safetensorsDir, vocabPath, mergesPath string) (*Model, error) {
	cfg, err := LoadConfig(configPath)
	if err != nil {
		return nil, fmt.Errorf("config: %w", err)
	}

	files, err := loader.ListSafetensors(safetensorsDir)
	if err != nil {
		return nil, fmt.Errorf("list safetensors: %w", err)
	}
	if len(files) == 0 {
		return nil, fmt.Errorf("niciun fișier .safetensors în %s", safetensorsDir)
	}

	weights := make(map[string][]float32)
	for _, f := range files {
		fd, err := loader.Open(f)
		if err != nil {
			return nil, fmt.Errorf("open %s: %w", f, err)
		}
		for _, name := range fd.TensorNames() {
			vals, err := fd.ReadTensorF32(name)
			if err != nil {
				fd.Close()
				return nil, fmt.Errorf("read %s from %s: %w", name, f, err)
			}
			if _, exists := weights[name]; exists {
				continue // shard duplicat
			}
			weights[name] = vals
		}
		fd.Close()
	}

	tok, err := tokenizer.New(vocabPath, mergesPath, "")
	if err != nil {
		return nil, fmt.Errorf("tokenizer: %w", err)
	}

	m := &Model{
		cfg:     cfg,
		tok:     tok,
		weights: weights,
		rng:     rand.New(rand.NewSource(42)),
		BOSId:   cfg.BosTokenId,
		EOSId:   cfg.EosTokenId,
	}
	m.initKVCaches()
	m.initMoELayers()
	return m, nil
}

func (m *Model) initMoELayers() {
	cfg := m.cfg
	if !cfg.IsMoE() {
		return
	}
	m.moeLayers = make([]*moe.MoeLayer, cfg.NumHiddenLayers)

	// Buget expert cache (MB)
	cacheMB := cfg.ExpertCacheMB
	if cacheMB <= 0 {
		cacheMB = 512
	}
	m.moeCache = moe.NewExpertCache(cacheMB)
	m.moeEnabled = true

	// Determină care layere sunt MoE.
	moeStart := cfg.MoELayerStart
	if moeStart <= 0 {
		// Dacă nu e specificat, ultimele layere cu experți sunt MoE.
		moeStart = cfg.NumHiddenLayers // fallback: nimic
	}
	if moeStart < 0 {
		moeStart = 0
	}
	if moeStart > cfg.NumHiddenLayers {
		moeStart = cfg.NumHiddenLayers
	}

	for layer := moeStart; layer < cfg.NumHiddenLayers; layer++ {
		prefix := fmt.Sprintf("model.layers.%d.", layer)

		// Nume tensorilor Qwen3-MoE style.
		gateName := prefix + "mlp.gate.weight"
		expertGate := prefix + "mlp.experts.gate_proj.weight"
		expertUp := prefix + "mlp.experts.up_proj.weight"
		expertDown := prefix + "mlp.experts.down_proj.weight"
		sharedGate := prefix + "mlp.shared_experts.gate_proj.weight"
		sharedUp := prefix + "mlp.shared_experts.up_proj.weight"
		sharedDown := prefix + "mlp.shared_experts.down_proj.weight"

		spec := moe.LayerSpec{
			Layer:          layer,
			NumExperts:     cfg.NumExperts,
			ExpertsPerTok:  cfg.NumExpertsPerTok,
			Hidden:         cfg.HiddenSize,
			Intermediate:   cfg.MoeIntermediateSize,
			SharedExperts:  cfg.SharedExperts,
			GateWeightName: gateName,
			ExpertGateName: expertGate,
			ExpertUpName:   expertUp,
			ExpertDownName: expertDown,
			SharedGateName: sharedGate,
			SharedUpName:   sharedUp,
			SharedDownName: sharedDown,
		}

		ml, err := moe.BuildMoeLayerStacked(spec, m.weights)
		if err != nil {
			// Dacă nu găsim tensorii MoE pentru acest layer, lăsăm nil (dense fallback).
			continue
		}
		m.moeLayers[layer] = ml
	}
}

func (m *Model) initKVCaches() {
	numKV := m.cfg.NumKeyValueHeads
	if numKV <= 0 {
		numKV = m.cfg.NumAttentionHeads
	}
	headDim := m.cfg.KVHeadDim()
	m.kvCaches = make([]*KVCacheF32, m.cfg.NumHiddenLayers)
	for i := 0; i < m.cfg.NumHiddenLayers; i++ {
		m.kvCaches[i] = newKVCacheF32(numKV, headDim, m.cfg.MaxPositionEmbeddings)
	}
}

// Reset curăță toate KV cache-urile (nouă secvență / sesiune).
func (m *Model) Reset() {
	for _, c := range m.kvCaches {
		c.Reset()
	}
}

// weight returnează tensorul cu numele dat sau eroare.
func (m *Model) weight(name string) ([]float32, error) {
	w, ok := m.weights[name]
	if !ok {
		return nil, fmt.Errorf("greutate negăsită: %s", name)
	}
	return w, nil
}

// Prefill procesează întregul prompt, umplere KV cache, returnează logits
// pentru ultima poziție [vocab_size].
func (m *Model) Prefill(tokens []int) ([]float32, error) {
	m.Reset()
	return m.forwardTokens(tokens, 0)
}

// ForwardOne procesează un singur token folosind KV cache-ul existent,
// returnează logits pentru quel token. Poziția este luată din lungimea cache-ului.
func (m *Model) ForwardOne(token int) ([]float32, error) {
	pos := 0
	if len(m.kvCaches) > 0 {
		pos = m.kvCaches[0].seq
	}
	return m.forwardTokens([]int{token}, pos)
}

// forwardTokens procesează o secvență de tokeni (fără Reset) începând de la
// poziția startPos și returnează logits pentru ultima poziție.
func (m *Model) forwardTokens(tokens []int, startPos int) ([]float32, error) {
	cfg := m.cfg
	seq := len(tokens)
	if seq == 0 {
		return nil, fmt.Errorf("secvență goală")
	}
	hidden := cfg.HiddenSize
	headDim := cfg.HeadDimVal()
	numHeads := cfg.NumAttentionHeads
	numKV := cfg.NumKeyValueHeads
	if numKV <= 0 {
		numKV = numHeads
	}

	// 1. Embedding
	emb, err := m.weight("model.embed_tokens.weight")
	if err != nil {
		return nil, err
	}
	h := make([]float32, seq*hidden)
	for i, t := range tokens {
		if t < 0 || t >= cfg.VocabSize {
			t = 0
		}
		copy(h[i*hidden:], emb[t*hidden:])
	}

	positions := make([]int, seq)
	for i := range positions {
		positions[i] = startPos + i
	}

	// 2. Layers
	for layer := 0; layer < cfg.NumHiddenLayers; layer++ {
		prefix := fmt.Sprintf("model.layers.%d.", layer)

		// a. input layernorm
		ln1w, _ := m.weight(prefix + "input_layernorm.weight")
		hNorm := rmsnormGo(h, ln1w, seq, hidden, float32(cfg.RMSNormEps))

		// b. QKV projections
		qProj, _ := m.weight(prefix + "self_attn.q_proj.weight")
		kProj, _ := m.weight(prefix + "self_attn.k_proj.weight")
		vProj, _ := m.weight(prefix + "self_attn.v_proj.weight")
		oProj, _ := m.weight(prefix + "self_attn.o_proj.weight")

		q := matVec(hNorm, qProj, seq, hidden, numHeads*headDim) // [seq, q_dim]
		k := matVec(hNorm, kProj, seq, hidden, numKV*headDim)    // [seq, kv_dim]
		v := matVec(hNorm, vProj, seq, hidden, numKV*headDim)    // [seq, kv_dim]

		qHeads := reshape3D(q, seq, numHeads, headDim)
		kHeads := reshape3D(k, seq, numKV, headDim)
		vHeads := reshape3D(v, seq, numKV, headDim)

		// Qwen3 aplicÄƒ QK-norm pe fiecare cap de atenÈ›ie, Ã®nainte de RoPE.
		qNormW, err := m.weight(prefix + "self_attn.q_norm.weight")
		if err != nil {
			return nil, fmt.Errorf("q_norm layer %d: %w", layer, err)
		}
		kNormW, err := m.weight(prefix + "self_attn.k_norm.weight")
		if err != nil {
			return nil, fmt.Errorf("k_norm layer %d: %w", layer, err)
		}
		if len(qNormW) != headDim || len(kNormW) != headDim {
			return nil, fmt.Errorf("q_norm/k_norm layer %d: dim %d/%d, aÅŸteptat %d", layer, len(qNormW), len(kNormW), headDim)
		}
		rmsnormHeads(qHeads, qNormW, numHeads, headDim, float32(cfg.RMSNormEps))
		rmsnormHeads(kHeads, kNormW, numKV, headDim, float32(cfg.RMSNormEps))

		// RoPE per poziție (aplasat pe q și k)
		base := cfg.RopeTheta
		if base <= 0 {
			base = 1000000.0
		}
		applyRoPE(qHeads, kHeads, seq, numHeads, numKV, headDim, positions, base)

		// c. Actualizare KV cache + atenție causală
		kcache := m.kvCaches[layer]
		kFlat := flatten3D(kHeads)
		vFlat := flatten3D(vHeads)
		kcache.Append(kFlat, vFlat, seq)

		scale := 1.0 / math.Sqrt(float64(headDim))
		attnOut := make([]float32, seq*numHeads*headDim)

		// Pentru GQA: query head hd mappează la kvHd = hd * numKV / numHeads
		cacheLen := len(kcache.kData) / (numKV * headDim)
		mask := make([]int32, cacheLen)

		for i := 0; i < seq; i++ {
			for hd := 0; hd < numHeads; hd++ {
				kvHd := hd * numKV / numHeads
				outOff := (i*numHeads + hd) * headDim

				// Cacheul conține toți tokenii procesați; pentru prefill,
				// tokenii viitori (t > startPos+i) trebuie mascați. Pentru
				// decode (seq=1) toate intrările sunt trecute.
				curPos := startPos + i
				for t := 0; t < cacheLen; t++ {
					if t <= curPos {
						mask[t] = 1
					} else {
						mask[t] = 0
					}
				}

				qVec := qHeads[i][hd]

				kBatch := make([]float32, cacheLen*headDim)
				vBatch := make([]float32, cacheLen*headDim)
				for t := 0; t < cacheLen; t++ {
					kcOff := t*numKV*headDim + kvHd*headDim
					copy(kBatch[t*headDim:], kcache.kData[kcOff:kcOff+headDim])
					copy(vBatch[t*headDim:], kcache.vData[kcOff:kcOff+headDim])
				}

				res, err := kernels.Attention(qVec, kBatch, vBatch, 1, cacheLen, headDim, 1, mask, float32(scale))
				if err != nil {
					return nil, fmt.Errorf("attention layer %d: %w", layer, err)
				}
				copy(attnOut[outOff:], res)
			}
		}

		// o_proj: [seq, numHeads*head_dim] @ o_proj^T → [seq, hidden]
		attnProj := matVec(attnOut, oProj, seq, numHeads*headDim, hidden)

		// residual
		for i := 0; i < seq*hidden; i++ {
			h[i] = h[i] + attnProj[i]
		}

		// d. post-attention layernorm
		ln2w, _ := m.weight(prefix + "post_attention_layernorm.weight")
		hNorm2 := rmsnormGo(h, ln2w, seq, hidden, float32(cfg.RMSNormEps))

		// e. MLP (SwiGLU dense) sau MoE
		if m.moeEnabled && m.moeLayers[layer] != nil {
			// MoE: aplicăm router + experți pe fiecare token
			mlpOut := make([]float32, seq*hidden)
			for i := 0; i < seq; i++ {
				x := hNorm2[i*hidden : (i+1)*hidden]
				out, err := m.moeLayers[layer].Forward(x)
				if err != nil {
					return nil, fmt.Errorf("moe layer %d token %d: %w", layer, i, err)
				}
				copy(mlpOut[i*hidden:], out)
			}
			for i := 0; i < seq*hidden; i++ {
				h[i] = h[i] + mlpOut[i]
			}
		} else {
			// dense SwiGLU
			gateW, _ := m.weight(prefix + "mlp.gate_proj.weight")
			upW, _ := m.weight(prefix + "mlp.up_proj.weight")
			downW, _ := m.weight(prefix + "mlp.down_proj.weight")

			mlpOut := make([]float32, seq*hidden)
			for i := 0; i < seq; i++ {
				x := hNorm2[i*hidden : (i+1)*hidden]
				out, err := kernels.SwiGLU(x, hidden, cfg.IntermediateSize, gateW, upW, downW)
				if err != nil {
					return nil, fmt.Errorf("swiglu layer %d: %w", layer, err)
				}
				copy(mlpOut[i*hidden:], out)
			}

			for i := 0; i < seq*hidden; i++ {
				h[i] = h[i] + mlpOut[i]
			}
		}
	}

	// 3. Final norm
	normW, _ := m.weight("model.norm.weight")
	h = rmsnormGo(h, normW, seq, hidden, float32(cfg.RMSNormEps))

	// 4. LM head → logit pentru ultima poziție
	last := h[(seq-1)*hidden : seq*hidden]
	var lmHead []float32
	if cfg.TieWordEmbeddings {
		lmHead = emb
	} else {
		lmHead, _ = m.weight("lm_head.weight")
	}
	logits := matVecOne(last, lmHead, hidden, cfg.VocabSize)

	return logits, nil
}

// GenConfig parametrează generarea.
type GenConfig struct {
	MaxNewTokens      int
	Temperature       float64
	TopK              int
	TopP              float64
	RepetitionPenalty float64
	EOSToken          int
}

// sample alege următorul token cu temperature / top-k / top-p / repetition penalty.
func sample(logits []float32, temperature float64, topK int, topP float64,
	repPenalty float64, used []int, rng *rand.Rand) int {
	vocab := len(logits)
	scores := make([]float64, vocab)
	for i, v := range logits {
		scores[i] = float64(v)
	}

	// Repetition penalty
	if repPenalty > 1.0 && len(used) > 0 {
		seen := make(map[int]bool)
		for _, t := range used {
			if t >= 0 && t < vocab {
				seen[t] = true
			}
		}
		for t := range seen {
			if scores[t] > 0 {
				scores[t] /= repPenalty
			} else {
				scores[t] *= repPenalty
			}
		}
	}

	// Temperature
	if temperature <= 0 {
		best := 0
		for i := 1; i < vocab; i++ {
			if scores[i] > scores[best] {
				best = i
			}
		}
		return best
	}
	for i := range scores {
		scores[i] /= temperature
	}

	// Top-k
	if topK > 0 && topK < vocab {
		type pair struct {
			idx int
			val float64
		}
		pairs := make([]pair, vocab)
		for i := range scores {
			pairs[i] = pair{i, scores[i]}
		}
		for i := 0; i < topK; i++ {
			best := i
			for j := i + 1; j < vocab; j++ {
				if pairs[j].val > pairs[best].val {
					best = j
				}
			}
			pairs[i], pairs[best] = pairs[best], pairs[i]
		}
		for i := topK; i < vocab; i++ {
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
	if topP > 0 && topP < 1.0 {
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
			if cum > topP {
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

	// Sample categoric
	r := rng.Float64()
	var cum float64
	for i, v := range scores {
		cum += v
		if r < cum {
			return i
		}
	}
	return vocab - 1
}

// GenerateStream rulează prefill pe prompt, apoi decode token cu token,
// apelând emit pentru fiecare token generat (inclusiv la stream real).
// EOS-ul nu este emis inclus în ieșire.
func (m *Model) GenerateStream(prompt string, g GenConfig, emit func(int) error) ([]int, string, error) {
	ids, err := m.tok.Encode(prompt, false)
	if err != nil {
		return nil, "", err
	}
	if len(ids) == 0 {
		if m.EOSId >= 0 {
			ids = append(ids, m.EOSId)
		} else {
			ids = append(ids, 0)
		}
	}

	m.Reset()
	generated := make([]int, 0, g.MaxNewTokens)

	// Prefill pe tot promptul
	cur := make([]int, len(ids))
	copy(cur, ids)

	logits, err := m.Prefill(cur)
	if err != nil {
		return nil, "", fmt.Errorf("prefill: %w", err)
	}

	for step := 0; step < g.MaxNewTokens; step++ {
		next := sample(logits, g.Temperature, g.TopK, g.TopP, g.RepetitionPenalty, cur, m.rng)

		if (g.EOSToken >= 0 && next == g.EOSToken) || (m.EOSId >= 0 && next == m.EOSId) {
			break
		}

		if err := emit(next); err != nil {
			return generated, "", err
		}
		generated = append(generated, next)
		cur = append(cur, next)

		logits, err = m.ForwardOne(next)
		if err != nil {
			return generated, "", fmt.Errorf("forward step %d: %w", step, err)
		}
	}

	decoded, err := m.tok.Decode(generated)
	if err != nil {
		return generated, "", err
	}
	return generated, decoded, nil
}

// Generate rulează generarea completă și returnează id-urile și textul.
func (m *Model) Generate(prompt string, g GenConfig) ([]int, string, error) {
	var generated []int
	_, decoded, err := m.GenerateStream(prompt, g, func(tok int) error {
		generated = append(generated, tok)
		return nil
	})
	return generated, decoded, err
}

// rmsnormGo aplică RMSNorm pe [seq, hidden].
func rmsnormGo(x, weight []float32, seq, hidden int, eps float32) []float32 {
	out := make([]float32, len(x))
	for i := 0; i < seq; i++ {
		row := x[i*hidden : (i+1)*hidden]
		var sum float32
		for _, v := range row {
			sum += v * v
		}
		scale := float32(1.0) / float32(math.Sqrt(float64(sum)/float64(hidden)+float64(eps)))
		for j := 0; j < hidden; j++ {
			out[i*hidden+j] = weight[j] * row[j] * scale
		}
	}
	return out
}

// matVec calculează out = x [batch, in_dim] @ W [out_dim, in_dim]^T.
// W este memorată [out_dim, in_dim]: W[o][i] = W[o*in_dim + i].
// out[b][o] = Σ_i x[b][i] * W[o][i].
func matVec(x []float32, W []float32, batch, inDim, outDim int) []float32 {
	out := make([]float32, batch*outDim)
	for b := 0; b < batch; b++ {
		xb := x[b*inDim:]
		ob := out[b*outDim:]
		for o := 0; o < outDim; o++ {
			var acc float32
			Wo := W[o*inDim:]
			for i := 0; i < inDim; i++ {
				acc += xb[i] * Wo[i]
			}
			ob[o] = acc
		}
	}
	return out
}

// matVecOne calculează logits = x [in_dim] @ W [vocab, in_dim]^T → [vocab].
func matVecOne(x []float32, W []float32, inDim, vocab int) []float32 {
	out := make([]float32, vocab)
	for o := 0; o < vocab; o++ {
		var acc float32
		Wo := W[o*inDim:]
		for i := 0; i < inDim; i++ {
			acc += x[i] * Wo[i]
		}
		out[o] = acc
	}
	return out
}

// reshape3D transformă flat [seq, heads, head_dim] în [][][head_dim].
func reshape3D(flat []float32, seq, heads, headDim int) [][][]float32 {
	out := make([][][]float32, seq)
	idx := 0
	for i := 0; i < seq; i++ {
		out[i] = make([][]float32, heads)
		for h := 0; h < heads; h++ {
			out[i][h] = flat[idx : idx+headDim]
			idx += headDim
		}
	}
	return out
}

func flatten3D(in [][][]float32) []float32 {
	seq := len(in)
	heads := len(in[0])
	headDim := len(in[0][0])
	out := make([]float32, seq*heads*headDim)
	idx := 0
	for i := 0; i < seq; i++ {
		for h := 0; h < heads; h++ {
			copy(out[idx:], in[i][h])
			idx += headDim
		}
	}
	return out
}

// rmsnormHeads aplicÄƒ RMSNorm pe fiecare cap [head_dim] din x [seq][heads][head_dim].
func rmsnormHeads(x [][][]float32, weight []float32, heads, headDim int, eps float32) {
	for i := range x {
		for h := 0; h < heads; h++ {
			row := x[i][h]
			var sum float32
			for d := 0; d < headDim; d++ {
				sum += row[d] * row[d]
			}
			scale := float32(1) / float32(math.Sqrt(float64(sum)/float64(headDim)+float64(eps)))
			for d := 0; d < headDim; d++ {
				row[d] = weight[d] * row[d] * scale
			}
		}
	}
}

// applyRoPE aplică rotații RoPE per poziție pe q și k (în loc).
// q/k: [seq][heads][head_dim], GPT-NeoX style (pairs i, i+half).
func applyRoPE(q, k [][][]float32, seq, numHeads, numKV, headDim int, positions []int, base float64) {
	half := headDim / 2
	for i := 0; i < seq; i++ {
		pos := float64(positions[i])
		for h := 0; h < numHeads; h++ {
			qh := q[i][h]
			for d := 0; d < half; d++ {
				theta := pos * math.Pow(base, -float64(2*d)/float64(headDim))
				cosT := math.Cos(theta)
				sinT := math.Sin(theta)
				q0, q1 := float64(qh[d]), float64(qh[d+half])
				qh[d] = float32(q0*cosT - q1*sinT)
				qh[d+half] = float32(q0*sinT + q1*cosT)
			}
		}
		for h := 0; h < numKV; h++ {
			kh := k[i][h]
			for d := 0; d < half; d++ {
				theta := pos * math.Pow(base, -float64(2*d)/float64(headDim))
				cosT := math.Cos(theta)
				sinT := math.Sin(theta)
				k0, k1 := float64(kh[d]), float64(kh[d+half])
				kh[d] = float32(k0*cosT - k1*sinT)
				kh[d+half] = float32(k0*sinT + k1*cosT)
			}
		}
	}
}

// VocabSize returnează dimensiunea vocabularului.
func (m *Model) VocabSize() int {
	return m.cfg.VocabSize
}

// IDOf returnează id-ul unui token.
func (m *Model) IDOf(tok string) int {
	return m.tok.IdOf(tok)
}

// TokenOf returnează textul pentru un id.
func (m *Model) TokenOf(id int) string {
	return m.tok.TokenOf(id)
}

// Encode transformă text în id-uri (fără special tokens).
func (m *Model) Encode(text string) ([]int, error) {
	return m.tok.Encode(text, false)
}

// Decode transformă id-urile înapoi în text.
func (m *Model) Decode(ids []int) (string, error) {
	return m.tok.Decode(ids)
}

// EnsureNotEmpty verifică că modelul are greutăți.
func (m *Model) EnsureNotEmpty() error {
	if len(m.weights) == 0 {
		return fmt.Errorf("model fără greutăți")
	}
	return nil
}

// MoEStats returnează metrici ale cache-ului de experți (hit_rate, evictions, etc.).
func (m *Model) MoEStats() map[string]interface{} {
	if m.moeCache == nil {
		return map[string]interface{}{"enabled": false}
	}
	stats := m.moeCache.Stats()
	stats["enabled"] = true
	return stats
}

// EnableExpertStreaming activează/dezactivează streamingul de experți de pe SSD
// (I/O unbuffered, FILE_FLAG_NO_BUFFERING). Nu este implementat pentru Qwen3-0.6B (dense).
func (m *Model) EnableExpertStreaming(enabled bool) {
	m.moeEnabled = m.moeEnabled && enabled // placeholder; infra e în pkg/moe/stream.go
}
