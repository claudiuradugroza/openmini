package moe

// cache.go — Expert cache LRU global, buget configurabil (MB).
// Metrici expuse: hit_rate, bytes_read_total, evictions_total.

import (
	"container/list"
	"sync"
)

// cachedExpert este o intrare în cache.
type cachedExpert struct {
	key    uint64 // (layer<<32) | expert_id
	expert *Expert
	size   int64 // bytes
}

// ExpertCache este un cache LRU thread-safe pentru experți MoE.
type ExpertCache struct {
	mu       sync.Mutex
	ll       *list.List
	items    map[uint64]*list.Element
	maxBytes int64
	curBytes int64

	// Metrici
	Hits      uint64
	Misses    uint64
	BytesRead uint64
	Evictions uint64
}

func NewExpertCache(maxMB int64) *ExpertCache {
	return &ExpertCache{
		ll:       list.New(),
		items:    make(map[uint64]*list.Element),
		maxBytes: maxMB * 1024 * 1024,
	}
}

// Get returnează expertul pentru cheia dată sau (nil, false) dacă nu e în cache.
func (c *ExpertCache) Get(key uint64) (*Expert, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if el, ok := c.items[key]; ok {
		c.ll.MoveToFront(el)
		c.Hits++
		return el.Value.(*cachedExpert).expert, true
	}
	c.Misses++
	return nil, false
}

// Put adaugă/actualizează expertul în cache, respectând bugetul (LRU eviction).
func (c *ExpertCache) Put(key uint64, expert *Expert, size int64) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if el, ok := c.items[key]; ok {
		cur := el.Value.(*cachedExpert)
		c.curBytes -= cur.size
		cur.expert = expert
		cur.size = size
		c.ll.MoveToFront(el)
		return
	}
	el := c.ll.PushFront(&cachedExpert{key: key, expert: expert, size: size})
	c.items[key] = el
	c.curBytes += size
	for c.curBytes > c.maxBytes && c.ll.Len() > 0 {
		last := c.ll.Back()
		if last == nil {
			break
		}
		c.ll.Remove(last)
		ce := last.Value.(*cachedExpert)
		delete(c.items, ce.key)
		c.curBytes -= ce.size
		c.Evictions++
	}
}

// HitRate returnează raportul hit/(hit+miss).
func (c *ExpertCache) HitRate() float64 {
	total := float64(c.Hits + c.Misses)
	if total == 0 {
		return 0
	}
	return float64(c.Hits) / total
}

// Stats returnează metrici.
func (c *ExpertCache) Stats() map[string]interface{} {
	c.mu.Lock()
	defer c.mu.Unlock()
	return map[string]interface{}{
		"hit_rate":         c.HitRate(),
		"hits":             c.Hits,
		"misses":           c.Misses,
		"bytes_read_total": c.BytesRead,
		"evictions_total":  c.Evictions,
		"cur_bytes":        c.curBytes,
		"max_bytes":        c.maxBytes,
		"items":            len(c.items),
	}
}
