package api

// server.go — API OpenAI-compatibil (HTTP/JSON + SSE) pentru OpenMini.
// Endpoints: GET /v1/models, POST /v1/chat/completions (stream SSE).

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"

	"openmini/pkg/engine"
	"openmini/pkg/sampling"
)

// ChatMessage este un mesaj dintr-o conversație.
type ChatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// ChatCompletionRequest este cererea OpenAI /v1/chat/completions.
// Câmpurile numerice sunt pointeri ca să putem distinge valoarea lipsă (0)
// de valoarea explicită 0 (ex. temperature=0 pentru greedy).
type ChatCompletionRequest struct {
	Model       string        `json:"model"`
	Messages    []ChatMessage `json:"messages"`
	Temperature *float64      `json:"temperature"`
	TopP        *float64      `json:"top_p"`
	TopK        *int          `json:"top_k"`
	MaxTokens   *int          `json:"max_tokens"`
	Stream      bool          `json:"stream"`
	Seed        int64         `json:"seed"`
}

// ChatCompletionResponse este răspunsul (non-stream).
type ChatCompletionResponse struct {
	ID      string   `json:"id"`
	Object  string   `json:"object"`
	Created int64    `json:"created"`
	Model   string   `json:"model"`
	Choices []Choice `json:"choices"`
}

type Choice struct {
	Index        int          `json:"index"`
	Message      *ChatMessage `json:"message,omitempty"`
	Delta        *ChatMessage `json:"delta,omitempty"`
	FinishReason string       `json:"finish_reason"`
}

// ModelInfo listează modelele disponibile.
type ModelInfo struct {
	ID      string `json:"id"`
	Object  string `json:"object"`
	Created int64  `json:"created"`
	OwnedBy string `json:"owned_by"`
}

// ModelsList este răspunsul GET /v1/models.
type ModelsList struct {
	Object string      `json:"object"`
	Data   []ModelInfo `json:"data"`
}

// Server expune API-ul OpenAI pe peste un model OpenMini.
type Server struct {
	model   *engine.Model
	sampler *sampling.Sampler
	modelID string
	mu      sync.Mutex
}

// NewServer creează un server API.
func NewServer(model *engine.Model, modelID string) *Server {
	return &Server{
		model:   model,
		modelID: modelID,
		sampler: sampling.New(sampling.Config{Temperature: 0.7, TopP: 0.9, Seed: 42}),
	}
}

func (s *Server) handleModels(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	list := ModelsList{
		Object: "list",
		Data: []ModelInfo{
			{ID: s.modelID, Object: "model", Created: time.Now().Unix(), OwnedBy: "openmini"},
		},
	}
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(list)
}

func (s *Server) handleChatCompletions(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	body, err := io.ReadAll(r.Body)
	if err != nil {
		http.Error(w, "bad request", http.StatusBadRequest)
		return
	}
	var req ChatCompletionRequest
	if err := json.Unmarshal(body, &req); err != nil {
		http.Error(w, "bad request", http.StatusBadRequest)
		return
	}
	maxTokens := 128
	if req.MaxTokens != nil {
		maxTokens = *req.MaxTokens
	}
	temperature := 0.7
	if req.Temperature != nil {
		temperature = *req.Temperature
	}
	topP := 0.9
	if req.TopP != nil {
		topP = *req.TopP
	}
	topK := 0
	if req.TopK != nil {
		topK = *req.TopK
	}

	prompt := buildChatPrompt(req.Messages)

	cfg := sampling.Config{
		Temperature:       temperature,
		TopP:              topP,
		TopK:              topK,
		RepetitionPenalty: 1.0,
		Seed:              req.Seed,
	}
	sampler := sampling.New(cfg)

	created := time.Now().Unix()
	id := fmt.Sprintf("chatcmpl-%d", created)

	if req.Stream {
		s.mu.Lock()
		defer s.mu.Unlock()
		s.streamChat(w, r.Context(), req, prompt, sampler, id, created, cfg, maxTokens)
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.nonStreamChat(w, r.Context(), req, prompt, sampler, id, created, cfg, maxTokens)
}

func messagesToPrompt(msgs []ChatMessage) string {
	var b strings.Builder
	for _, m := range msgs {
		b.WriteString(m.Role)
		b.WriteString(": ")
		b.WriteString(m.Content)
		b.WriteString("\n")
	}
	return b.String()
}

// buildChatPrompt aplica șablonul de chat Qwen3 (special-uri recunoscute de
// tokenizer). Fără acest șablon, modelul nu primește formatul corect de turn.
func buildChatPrompt(messages []ChatMessage) string {
	var b strings.Builder
	writtenSystem := false
	for _, m := range messages {
		if m.Role != "system" {
			continue
		}
		b.WriteString("<|im_start|>system\n")
		b.WriteString(m.Content)
		b.WriteString("<|im_end|>\n")
		writtenSystem = true
		break
	}
	if !writtenSystem {
		b.WriteString("<|im_start|>system\nYou are a helpful assistant. /no_think<|im_end|>\n")
	}
	for _, m := range messages {
		if m.Role == "system" {
			continue
		}
		b.WriteString("<|im_start|>")
		b.WriteString(m.Role)
		b.WriteString("\n")
		b.WriteString(m.Content)
		b.WriteString("<|im_end|>\n")
	}
	b.WriteString("<|im_start|>assistant\n")
	return b.String()
}

// stripThinking elimină blocul <think>...</think> (Qwen3) din textul final.
func stripThinking(text string) string {
	trimmed := strings.TrimSpace(text)
	if !strings.HasPrefix(trimmed, "<") {
		return text
	}
	end := strings.Index(trimmed, ">")
	if end < 0 {
		return ""
	}
	rest := trimmed[end+1:]
	if i := strings.Index(rest, ">"); i >= 0 {
		return strings.TrimSpace(rest[i+1:])
	}
	return ""
}

func (s *Server) nonStreamChat(w http.ResponseWriter, ctx context.Context, req ChatCompletionRequest, prompt string,
	sampler *sampling.Sampler, id string, created int64, cfg sampling.Config, maxTokens int) {
	_, text, err := s.model.GenerateStream(prompt, engine.GenConfig{
		MaxNewTokens: maxTokens,
		Temperature:  cfg.Temperature,
		TopK:         cfg.TopK,
		TopP:         cfg.TopP,
		EOSToken:     s.model.EOSId,
	}, func(_ int) error {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		return nil
	})
	if err != nil {
		if ctx.Err() != nil {
			return
		}
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	resp := ChatCompletionResponse{
		ID:      id,
		Object:  "chat.completion",
		Created: created,
		Model:   s.modelID,
		Choices: []Choice{{Index: 0, Message: &ChatMessage{Role: "assistant", Content: stripThinking(text)}, FinishReason: "stop"}},
	}
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(resp)
}

func (s *Server) streamChat(w http.ResponseWriter, ctx context.Context, req ChatCompletionRequest, prompt string,
	sampler *sampling.Sampler, id string, created int64, cfg sampling.Config, maxTokens int) {
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	flusher, _ := w.(http.Flusher)

	// Primul chunk cu rol, înainte de generare.
	first := map[string]interface{}{
		"id":      id,
		"object":  "chat.completion.chunk",
		"created": created,
		"model":   s.modelID,
		"choices": []map[string]interface{}{
			{"index": 0, "delta": map[string]interface{}{"role": "assistant"}},
		},
	}
	s.writeSSE(w, flusher, first)

	emitted := false
	emitContent := func(text string) error {
		emitted = true
		chunk := map[string]interface{}{
			"id":      id,
			"object":  "chat.completion.chunk",
			"created": created,
			"model":   s.modelID,
			"choices": []map[string]interface{}{
				{"index": 0, "delta": map[string]interface{}{"content": text}},
			},
		}
		s.writeSSE(w, flusher, chunk)
		return nil
	}
	var inThink bool
	thinkID := s.model.IDOf("<think>")
	endThinkID := s.model.IDOf("</think>")
	_, _, err := s.model.GenerateStream(prompt, engine.GenConfig{
		MaxNewTokens: maxTokens,
		Temperature:  cfg.Temperature,
		TopK:         cfg.TopK,
		TopP:         cfg.TopP,
		EOSToken:     s.model.EOSId,
	}, func(tok int) error {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if tok == thinkID {
			inThink = true
			return nil
		}
		if tok == endThinkID {
			inThink = false
			return nil
		}
		text := s.model.TokenOf(tok)
		if inThink {
			if idx := strings.Index(text, "</think>"); idx >= 0 {
				if rest := text[idx+len("</think>"):]; rest != "" {
					if err := emitContent(rest); err != nil {
						return err
					}
				}
				inThink = false
			}
			return nil
		}
		if idx := strings.Index(text, "<think>"); idx >= 0 {
			if before := text[:idx]; before != "" {
				if err := emitContent(before); err != nil {
					return err
				}
			}
			if rest := text[idx+len("<think>"):]; rest != "" {
				if end := strings.Index(rest, "</think>"); end >= 0 {
					if after := rest[end+len("</think>"):]; after != "" {
						if err := emitContent(after); err != nil {
							return err
						}
					}
					inThink = false
				} else {
					inThink = true
				}
			}
			return nil
		}
		return emitContent(text)
	})
	if err != nil {
		if !emitted {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		errChunk := map[string]interface{}{
			"id":      id,
			"object":  "chat.completion.chunk",
			"created": created,
			"model":   s.modelID,
			"choices": []map[string]interface{}{
				{"index": 0, "delta": map[string]interface{}{}, "finish_reason": "error"},
			},
			"error": err.Error(),
		}
		s.writeSSE(w, flusher, errChunk)
		fmt.Fprintf(w, "data: [DONE]\n\n")
		flusher.Flush()
		return
	}

	done := map[string]interface{}{
		"id":      id,
		"object":  "chat.completion.chunk",
		"created": created,
		"model":   s.modelID,
		"choices": []map[string]interface{}{
			{"index": 0, "delta": map[string]interface{}{}, "finish_reason": "stop"},
		},
	}
	s.writeSSE(w, flusher, done)
	fmt.Fprintf(w, "data: [DONE]\n\n")
	flusher.Flush()
}

func (s *Server) writeSSE(w http.ResponseWriter, flusher http.Flusher, v interface{}) {
	b, _ := json.Marshal(v)
	fmt.Fprintf(w, "data: %s\n\n", b)
	flusher.Flush()
}

// Routes returnează un ServeMux cu rutele API.
func (s *Server) Routes() *http.ServeMux {
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/models", s.handleModels)
	mux.HandleFunc("/v1/chat/completions", s.handleChatCompletions)
	return mux
}
