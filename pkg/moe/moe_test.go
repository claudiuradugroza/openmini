package moe

import (
	"math"
	"testing"
)

func TestRouterTopKAndRenormalize(t *testing.T) {
	r := &Router{
		GateWeight: []float32{
			1, 0, 0, 0, // expert 0
			0, 1, 0, 0, // expert 1
			0, 0, 1, 0, // expert 2
			0, 0, 0, 1, // expert 3
		},
		Hidden:     4,
		NumExperts: 4,
		TopK:       2,
	}
	x := []float32{1, 2, 3, 4}
	res, err := r.Compute(x)
	if err != nil {
		t.Fatalf("Compute: %v", err)
	}
	if len(res.ExpertIdx) != 2 {
		t.Fatalf("expected 2 experts, got %d", len(res.ExpertIdx))
	}
	// logits = x·gate = [1+0+0+0, 0+2+0+0, 0+0+3+0, 0+0+0+4] = [1,2,3,4]
	// top-2 descrescător = experți 3 și 2
	want := []int{3, 2}
	for i, v := range want {
		if res.ExpertIdx[i] != v {
			t.Fatalf("ExpertIdx[%d] = %d, want %d", i, res.ExpertIdx[i], v)
		}
	}
	// weight-urile trebuie să sumeze 1
	var sum float32
	for _, w := range res.Weights {
		sum += w
	}
	if math.Abs(float64(sum-1)) > 1e-4 {
		t.Fatalf("weights sum = %f, want 1", sum)
	}
}

func TestRouterInvalid(t *testing.T) {
	r := &Router{Hidden: 4, NumExperts: 4, TopK: 5} // top-k > num_experts
	_, err := r.Compute([]float32{1, 2, 3, 4})
	if err == nil {
		t.Fatal("expected error for top-k > num_experts")
	}
}

func TestExpertCacheLRU(t *testing.T) {
	c := NewExpertCache(1) // 1 MB
	e := &Expert{Hidden: 4, Intermediate: 8}

	// miss
	if _, ok := c.Get(1); ok {
		t.Fatal("expected miss for empty cache")
	}

	// put + hit
	c.Put(1, e, 1024)
	got, ok := c.Get(1)
	if !ok || got != e {
		t.Fatal("expected hit after put")
	}

	// stats
	stats := c.Stats()
	if hr, ok := stats["hit_rate"].(float64); !ok || hr != 0.5 {
		t.Fatalf("hit_rate = %v, want 0.5", stats["hit_rate"])
	}
	if ev, ok := stats["evictions_total"].(uint64); !ok || ev != 0 {
		t.Fatalf("evictions = %v, want 0", stats["evictions_total"])
	}
}
