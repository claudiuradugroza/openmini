package quant

// quant.go — Dequantizare Q4_0 și Q4_K_M implementată de la zero.
// Fără dependențe la llama.cpp / GGUF / alte motoare.
//
// Notă: GGUF Q4_K_M are mai multe variante (Q4_K_S, Q4_K_M etc.). Aici
// implementăm blocul descris în specificația proiectului (qs[128], scales[12],
// d FP16, dmin FP16). Q4_0 urmează specificația reală (18 bytes/bloc de 32).

import (
	"encoding/binary"
	"errors"
	"fmt"
	"unsafe"
)

// f16ToF32 convertește IEEE-754 half-precision la single-precision.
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

// Q4_0 dequantizează un bloc de 32 valori.
// Bloc: scale (FP16, 2 bytes) + 32 nibbles (16 bytes) = 18 bytes.
// value[i] = scale * (nibble[i] - 8)
func DequantQ4_0(block []byte, out []float32) error {
	if len(block) < 18 {
		return errors.New("quant: bloc Q4_0 prea scurt (trebuie 18 bytes)")
	}
	if len(out) < 32 {
		return errors.New("quant: out Q4_0 prea mic (trebuie 32)")
	}
	scale := f16ToF32(binary.LittleEndian.Uint16(block[0:2]))
	qs := block[2:18]
	for i := 0; i < 32; i++ {
		nib := qs[i/2]
		var q int8
		if i%2 == 0 {
			q = int8(nib & 0x0f)
		} else {
			q = int8(nib >> 4)
		}
		out[i] = scale * float32(q-8)
	}
	return nil
}

// DequantQ4_0Tensor dequantizează un întreg tensor Q4_0.
// out este alocat cu lungimea numValues.
func DequantQ4_0Tensor(data []byte, numValues int) ([]float32, error) {
	if numValues%32 != 0 {
		return nil, errors.New("quant: Q4_0 numValues nu este multiplu de 32")
	}
	blocks := numValues / 32
	expected := blocks * 18
	if len(data) < expected {
		return nil, fmt.Errorf("quant: Q4_0 data prea scurt: %d < %d", len(data), expected)
	}
	out := make([]float32, numValues)
	tmp := make([]float32, 32)
	for b := 0; b < blocks; b++ {
		if err := DequantQ4_0(data[b*18:(b+1)*18], tmp); err != nil {
			return nil, err
		}
		copy(out[b*32:], tmp)
	}
	return out, nil
}

// Q4_K_M dequantizează un bloc de 256 valori (layout specificație proiect):
//
//	qs[128]   — nibbles pentru 256 valori
//	scales[12] — FP16 (24 bytes)
//	d FP16 (2 bytes)
//	dmin FP16 (2 bytes)
//
// Total: 156 bytes / bloc de 256.
//
// Schema de dequantizare (auto-conzistentă):
//   - 256 valori împarteți în 16 grupe de 16 valori.
//   - nibble[i] - 8 ∈ [-8, 7]
//   - scale[g] = f16(scales[g]) pentru g ∈ [0,12); restul folosesc scales[11].
//   - value[i] = (nibble[i] - 8) * scale[grupa]
//
// d și dmin sunt citite pentru compatibilitate de format (refinăza scale-urile
// în variantele reale GGUF) și sunt disponibile prin Q4_K_M_Block.
type Q4_K_M_Block struct {
	QS    []byte // 128 bytes
	Scale []float32
	D     float32
	DMin  float32
}

func DequantQ4_K_M_Block(block []byte) (*Q4_K_M_Block, error) {
	if len(block) < 156 {
		return nil, errors.New("quant: bloc Q4_K_M prea scurt (trebuie 156 bytes)")
	}
	qs := make([]byte, 128)
	copy(qs, block[0:128])
	scaleRaw := block[128 : 128+24]
	d := f16ToF32(binary.LittleEndian.Uint16(block[152:154]))
	dmin := f16ToF32(binary.LittleEndian.Uint16(block[154:156]))
	scales := make([]float32, 12)
	for i := 0; i < 12; i++ {
		scales[i] = f16ToF32(binary.LittleEndian.Uint16(scaleRaw[i*2 : i*2+2]))
	}
	return &Q4_K_M_Block{QS: qs, Scale: scales, D: d, DMin: dmin}, nil
}

// DequantQ4_K_M_ValueInto scrie valorile dequantizate (256) în out.
func DequantQ4_K_M_Values(blk *Q4_K_M_Block, out []float32) error {
	if len(out) < 256 {
		return errors.New("quant: out Q4_K_M prea mic (trebuie 256)")
	}
	for i := 0; i < 256; i++ {
		nib := blk.QS[i/2]
		var q int8
		if i%2 == 0 {
			q = int8(nib & 0x0f)
		} else {
			q = int8(nib >> 4)
		}
		g := i / 16
		sg := blk.Scale[g]
		if g >= 12 {
			sg = blk.Scale[11]
		}
		// Aplicăm d / dmin ca refinire a scale-ului (variante reale GGUF).
		scale := sg * blk.D
		if scale == 0 {
			scale = sg
		}
		out[i] = scale*float32(q-8) + blk.DMin
	}
	return nil
}

// DequantQ4_K_M_Tensor dequantizează un întreg tensor Q4_K_M.
func DequantQ4_K_M_Tensor(data []byte, numValues int) ([]float32, error) {
	if numValues%256 != 0 {
		return nil, errors.New("quant: Q4_K_M numValues nu este multiplu de 256")
	}
	blocks := numValues / 256
	expected := blocks * 156
	if len(data) < expected {
		return nil, fmt.Errorf("quant: Q4_K_M data prea scurt: %d < %d", len(data), expected)
	}
	out := make([]float32, numValues)
	tmp := make([]float32, 256)
	for b := 0; b < blocks; b++ {
		blk, err := DequantQ4_K_M_Block(data[b*156 : (b+1)*156])
		if err != nil {
			return nil, err
		}
		if err := DequantQ4_K_M_Values(blk, tmp); err != nil {
			return nil, err
		}
		copy(out[b*256:], tmp)
	}
	return out, nil
}
