package kvcache

// kvcache.go — KV cache cuantizat Q8_0 cu sliding window, implementat de la zero.
// Bloc Q8_0: scale (FP16, 2 bytes) + 32 int8 (32 bytes) = 34 bytes / 32 valori.

import (
	"errors"
	"unsafe"
)

const (
	q8BlockSize  = 32
	q8BlockBytes = 34 // 2 (scale) + 32 (int8)
)

// Q8Block reprezintă un bloc cuantizat Q8_0.
type Q8Block struct {
	Scale float32
	Qs    []int8 // 32 values
}

func f16ToF32(b uint16) float32 {
	s := int32(b >> 15)
	e := int32((b >> 10) & 0x1f)
	m := int32(b & 0x3ff)
	if e == 0 {
		if m == 0 {
			return float32(s) * -0.0
		}
		return float32(s*-1) * float32(m) * (1.0 / 16384.0) * (1.0 / 1024.0)
	}
	if e == 31 {
		if m == 0 {
			return float32(s) * -1.0 / 0.0
		}
		return float32(s) * -1.0
	}
	em := e - 15 + 127
	bits := uint32(uint32(s)<<31 | uint32(em)<<23 | uint32(m<<13))
	return *(*float32)(unsafe.Pointer(&bits))
}

// Dequantizează un bloc Q8_0 din 34 bytes.
func DequantQ8Block(data []byte) (Q8Block, error) {
	if len(data) < q8BlockBytes {
		return Q8Block{}, errors.New("kvcache: bloc Q8_0 prea scurt (34 bytes)")
	}
	blk := Q8Block{Scale: f16ToF32(readU16LE(data[0:2])), Qs: make([]int8, q8BlockSize)}
	for i := 0; i < q8BlockSize; i++ {
		blk.Qs[i] = int8(data[2+i])
	}
	return blk, nil
}

func (b Q8Block) Dequantize(out []float32) error {
	if len(out) < q8BlockSize {
		return errors.New("kvcache: out prea mic pentru bloc Q8_0")
	}
	for i := 0; i < q8BlockSize; i++ {
		out[i] = b.Scale * float32(b.Qs[i])
	}
	return nil
}

// Quantizează 32 float-uri într-un bloc Q8_0 (34 bytes).
func QuantizeQ8Block(vals []float32) ([]byte, error) {
	if len(vals) < q8BlockSize {
		return nil, errors.New("kvcache: vals prea puține (32)")
	}
	// scale = max(|val|) / 127
	var maxAbs float32
	for _, v := range vals[:q8BlockSize] {
		if a := absF32(v); a > maxAbs {
			maxAbs = a
		}
	}
	var scale float32
	if maxAbs > 0 {
		scale = maxAbs / 127.0
	}
	data := make([]byte, q8BlockBytes)
	copy(data[0:2], float32ToF16LE(scale))
	for i := 0; i < q8BlockSize; i++ {
		q := int32(vals[i] / scale)
		if q > 127 {
			q = 127
		}
		if q < -128 {
			q = -128
		}
		data[2+i] = byte(q)
	}
	return data, nil
}

// KVCacheQ8 stochează K și V cuantizate Q8_0 pentru un strat.
// Layout: [seq, num_kv_heads, head_dim], stocat pe blocuri de 32 valori pe ultima dimensiune.
type KVCacheQ8 struct {
	NumKVHeads int
	HeadDim    int
	// kBlocks[t][h] = lista de blocuri Q8 pentru token t, cap h
	kBlocks [][][]Q8Block // [seq][head][num_blocks_per_head_dim]
	vBlocks [][][]Q8Block
	seq     int

	// Sliding window
	SinkTokens int
	WindowSize int // 0 = fără sliding window (păstrează tot)
}

func NewKVCacheQ8(numKVHeads, headDim int) *KVCacheQ8 {
	return &KVCacheQ8{
		NumKVHeads: numKVHeads,
		HeadDim:    headDim,
		kBlocks:    make([][][]Q8Block, 0),
		vBlocks:    make([][][]Q8Block, 0),
	}
}

// Append adaugă K și V pentru `n` tokeni.
// k/v flat: [n, num_kv_heads, head_dim].
func (c *KVCacheQ8) Append(k, v []float32, n int) error {
	perTok := c.NumKVHeads * c.HeadDim
	if len(k) < n*perTok || len(v) < n*perTok {
		return errors.New("kvcache: k/v prea scurte")
	}
	blocksPerHead := (c.HeadDim + q8BlockSize - 1) / q8BlockSize
	for t := 0; t < n; t++ {
		kHead := make([][]Q8Block, c.NumKVHeads)
		vHead := make([][]Q8Block, c.NumKVHeads)
		base := t * perTok
		for h := 0; h < c.NumKVHeads; h++ {
			kOff := base + h*c.HeadDim
			vOff := base + h*c.HeadDim
			kBlocks := make([]Q8Block, blocksPerHead)
			vBlocks := make([]Q8Block, blocksPerHead)
			for b := 0; b < blocksPerHead; b++ {
				// ia 32 valori (sau remainder)
				vals := make([]float32, q8BlockSize)
				for d := 0; d < q8BlockSize; d++ {
					dd := b*q8BlockSize + d
					if dd < c.HeadDim {
						vals[d] = k[kOff+dd]
					}
				}
				data, err := QuantizeQ8Block(vals)
				if err != nil {
					return err
				}
				blk, err := DequantQ8Block(data)
				if err != nil {
					return err
				}
				kBlocks[b] = blk

				for d := 0; d < q8BlockSize; d++ {
					dd := b*q8BlockSize + d
					if dd < c.HeadDim {
						vals[d] = v[vOff+dd]
					}
				}
				data, err = QuantizeQ8Block(vals)
				if err != nil {
					return err
				}
				blk2, err := DequantQ8Block(data)
				if err != nil {
					return err
				}
				vBlocks[b] = blk2
			}
			kHead[h] = kBlocks
			vHead[h] = vBlocks
		}
		c.kBlocks = append(c.kBlocks, kHead)
		c.vBlocks = append(c.vBlocks, vHead)
		c.seq++
	}
	c.applySlidingWindow()
	return nil
}

func (c *KVCacheQ8) applySlidingWindow() {
	if c.WindowSize <= 0 {
		return
	}
	if c.seq <= c.SinkTokens+c.WindowSize {
		return
	}
	// păstrează primele SinkTokens și ultimele WindowSize
	keep := c.SinkTokens + c.WindowSize
	if keep >= c.seq {
		return
	}
	newK := make([][][]Q8Block, 0, keep)
	newV := make([][][]Q8Block, 0, keep)
	for t := 0; t < c.SinkTokens; t++ {
		newK = append(newK, c.kBlocks[t])
		newV = append(newV, c.vBlocks[t])
	}
	for t := c.seq - c.WindowSize; t < c.seq; t++ {
		newK = append(newK, c.kBlocks[t])
		newV = append(newV, c.vBlocks[t])
	}
	c.kBlocks = newK
	c.vBlocks = newV
	c.seq = keep
}

// GetKV returnează K și V dequantizați pentru tokenul t, capul h.
// outK/outV au lungime head_dim.
func (c *KVCacheQ8) GetKV(t, h int, outK, outV []float32) error {
	if t < 0 || t >= c.seq || h < 0 || h >= c.NumKVHeads {
		return errors.New("kvcache: index out of range")
	}
	if len(outK) < c.HeadDim || len(outV) < c.HeadDim {
		return errors.New("kvcache: out prea mic")
	}
	blocksPerHead := (c.HeadDim + q8BlockSize - 1) / q8BlockSize
	idx := 0
	for b := 0; b < blocksPerHead; b++ {
		blkK := c.kBlocks[t][h][b]
		blkV := c.vBlocks[t][h][b]
		n := q8BlockSize
		if idx+n > c.HeadDim {
			n = c.HeadDim - idx
		}
		// dequantizează doar primele n
		kk := blkK.Qs[:n]
		vv := blkV.Qs[:n]
		for d := 0; d < n; d++ {
			outK[idx+d] = blkK.Scale * float32(kk[d])
			outV[idx+d] = blkV.Scale * float32(vv[d])
		}
		idx += n
	}
	return nil
}

// Seq returnează numărul de tokeni în cache.
func (c *KVCacheQ8) Seq() int { return c.seq }

// MemoryBytes returnează estimativa memoriei ocupate (bytes).
func (c *KVCacheQ8) MemoryBytes() int64 {
	perTokPerHead := int64(((c.HeadDim + q8BlockSize - 1) / q8BlockSize) * q8BlockBytes)
	return int64(c.seq) * int64(c.NumKVHeads) * perTokPerHead * 2 // K + V
}

func absF32(v float32) float32 {
	if v < 0 {
		return -v
	}
	return v
}

func readU16LE(b []byte) uint16 {
	return uint16(b[0]) | uint16(b[1])<<8
}

func float32ToF16LE(v float32) []byte {
	bits := *(*uint32)(unsafe.Pointer(&v))
	s := uint16(bits >> 31)
	e := uint16((bits >> 23) & 0xff)
	m := uint16(bits & 0x7fffff)
	var h uint16
	h |= s << 15
	if e == 0 {
		h |= uint16(m >> 13)
	} else if e == 0xff {
		h |= 0x7c00
		if m != 0 {
			h |= 0x0200
		}
	} else {
		ne := int(e) - 127 + 15
		if ne >= 31 {
			h |= 0x7c00
		} else if ne <= 0 {
			h |= uint16(m >> (14 - ne))
		} else {
			h |= uint16(ne) << 10
			h |= uint16(m >> 13)
		}
	}
	return []byte{byte(h), byte(h >> 8)}
}
