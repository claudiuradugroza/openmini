package engine

import (
	"encoding/json"
	"os"
)

// Config descrie arhitectura modelului (citită din config.json HF).
// Este suficient de generic pentru Qwen3 (dense și MoE), DeepSeek, Mixtral,
// GLM-4 și Gemma 3. Câmpurile MoE sunt zero pentru modele dense.
type Config struct {
	VocabSize             int      `json:"vocab_size"`
	HiddenSize            int      `json:"hidden_size"`
	NumHiddenLayers       int      `json:"num_hidden_layers"`
	NumAttentionHeads     int      `json:"num_attention_heads"`
	NumKeyValueHeads      int      `json:"num_key_value_heads"`
	IntermediateSize      int      `json:"intermediate_size"`
	HeadDim               int      `json:"head_dim"` // 0 => hidden_size / num_attention_heads
	RMSNormEps            float64  `json:"rms_norm_eps"`
	RopeTheta             float64  `json:"rope_theta"`
	MaxPositionEmbeddings int      `json:"max_position_embeddings"`
	TieWordEmbeddings     bool     `json:"tie_word_embeddings"`
	ModelType             string   `json:"model_type"`
	Architectures         []string `json:"architectures"`
	BosTokenId            int      `json:"bos_token_id"`
	EosTokenId            int      `json:"eos_token_id"`

	// MoE (Qwen3-MoE, DeepSeek, Mixtral, GLM-4 AirX)
	NumExperts          int `json:"num_experts"`
	NumExpertsPerTok    int `json:"num_experts_per_tok"`
	MoeIntermediateSize int `json:"moe_intermediate_size"`
	SharedExperts       int `json:"shared_experts"` // 0/1/2 shared experts
	// DeepSeek specific
	NRoPELayers   int `json:"n_rope_layers"` // nr layere cu RoPE (DeepSeek-V2)
	QKNOpsHeadDim int `json:"qk_nope_head_dim"`
	QKROPEHeadDim int `json:"qk_rope_head_dim"`
	VHeadDim      int `json:"v_head_dim"`
	QKHeadDim     int `json:"qk_head_dim"`
	// Gemma3 specific
	LocalBaseFreq  float64 `json:"local_base_freq"`
	GlobalBaseFreq float64 `json:"global_base_freq"`
	// DeltaNet / linear attention (Qwen3.5)
	NumLinearAttnLayers int `json:"num_linear_attn_layers"` // layere DeltaNet (de la capăt)

	// MoE planificare per layer
	MoELayerStart int `json:"moe_layer_start"` // de la acest layer încolo sunt MoE (0 = toate dacă NumExperts>1)
	// Expert cache buget (MB). Default 512.
	ExpertCacheMB int64 `json:"expert_cache_mb"`
	// Streaming de experți de pe SSD (unbuffered I/O). Default false.
	ExpertStreaming bool `json:"expert_streaming"`
	// Calea directorului cu shard-urile de experți (pentru streaming SSD). Dacă gol, se folosește safetensorsDir.
	ExpertShardDir string `json:"expert_shard_dir"`
}

// HeadDim returnează dimensiunea capului de atenție.
func (c *Config) HeadDimVal() int {
	if c.HeadDim > 0 {
		return c.HeadDim
	}
	if c.NumAttentionHeads > 0 {
		return c.HiddenSize / c.NumAttentionHeads
	}
	return 64
}

// KVHeadDim returnează dimensiunea capului KV (DeepSeek are v_head_dim distinct).
func (c *Config) KVHeadDim() int {
	if c.VHeadDim > 0 {
		return c.VHeadDim
	}
	return c.HeadDimVal()
}

// IsMoE returnează true dacă modelul are experți MoE.
func (c *Config) IsMoE() bool {
	return c.NumExperts > 1 && c.NumExpertsPerTok > 0
}

// IsDense returnează true pentru modele dense (toți parametrii activi).
func (c *Config) IsDense() bool {
	return !c.IsMoE()
}

// numLayersLinearAttn returnează numărul de layere linear attention (DeltaNet)
func (c *Config) NumLinearAttn() int {
	return c.NumLinearAttnLayers
}

// LoadConfig citește un fișier config.json (format HuggingFace) și aplică
// valori implicite pentru câmpuri lipsă.
func LoadConfig(path string) (*Config, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var c Config
	if err := json.Unmarshal(data, &c); err != nil {
		return nil, err
	}
	// Implicite
	if c.RMSNormEps == 0 {
		c.RMSNormEps = 1e-5
	}
	if c.RopeTheta == 0 {
		c.RopeTheta = 1000000.0 // Qwen3 default
	}
	if c.MaxPositionEmbeddings == 0 {
		c.MaxPositionEmbeddings = 32768
	}
	if c.NumKeyValueHeads == 0 {
		c.NumKeyValueHeads = c.NumAttentionHeads
	}
	if c.HeadDim == 0 && c.NumAttentionHeads > 0 {
		c.HeadDim = c.HiddenSize / c.NumAttentionHeads
	}
	if c.HeadDim == 0 {
		c.HeadDim = 64
	}
	if c.ExpertCacheMB == 0 {
		c.ExpertCacheMB = 512
	}
	return &c, nil
}
