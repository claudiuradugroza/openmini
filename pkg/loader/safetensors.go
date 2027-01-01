package loader

// safetensors.go — Loader de tensori din formatul safetensors.
// Implementat de la zero, fără dependențe la llama.cpp / GGUF / etc.
//
// Format safetensors (specificație HF):
//   [8 bytes: uint64 LE lungimea header-ului JSON]
//   [N bytes:   header JSON]
//   [date tensori, brute, în ordine header-ului]
//
// Header JSON exemplu:
//   {
//     "model.embed_tokens.weight": {"dtype": "F32", "shape": [151936, 3072], "data_offsets": [0, 1868292096]},
//     "__meta__": {"format": "pt", ...}
//   }

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"unsafe"
)

// Dtype reprezintă tipul de date al unui tensor safetensors.
type Dtype string

const (
	F32    Dtype = "F32"
	F16    Dtype = "F16"
	BF16   Dtype = "BF16"
	I64    Dtype = "I64"
	I32    Dtype = "I32"
	I16    Dtype = "I16"
	I8     Dtype = "I8"
	U8     Dtype = "U8"
	BOOL   Dtype = "BOOL"
	F8E4M3 Dtype = "F8_E4M3"
	F8E5M2 Dtype = "F8_E5M2"
)

// SizeInBytes returnează dimensiunea în bytes a unui element pentru un dtype.
func (d Dtype) SizeInBytes() int64 {
	switch d {
	case F32:
		return 4
	case F16, BF16, I16:
		return 2
	case I8, U8, BOOL:
		return 1
	case I32:
		return 4
	case I64:
		return 8
	case F8E4M3, F8E5M2:
		return 1
	default:
		return 0
	}
}

// TensorMeta descrie metadatele unui tensor din header.
type TensorMeta struct {
	Dtype       Dtype   `json:"dtype"`
	Shape       []int64 `json:"shape"`
	DataOffsets []int64 `json:"data_offsets"`
}

// Tensor reprezintă un tensor încărcat (sau mapat) din fișierul safetensors.
type Tensor struct {
	Name   string
	Dtype  Dtype
	Shape  []int64
	Data   []byte // date brute (depană de mmap sau citire)
	Offset int64  // offset în fișier
	Length int64  // lungime în bytes
}

// NumElements returnează numărul total de elemente.
func (t *Tensor) NumElements() int64 {
	n := int64(1)
	for _, d := range t.Shape {
		n *= d
	}
	return n
}

// FileDesc deschide și citeste header-ul unui fișier safetensors.
type FileDesc struct {
	Path       string
	Header     map[string]TensorMeta
	Meta       map[string]json.RawMessage // cheia "__meta__"
	Size       int64
	DataOffset int64 // începutul zonei de date (după header)
	f          *os.File
}

// Open deschide un fișier safetensors și parsează header-ul JSON.
func Open(path string) (*FileDesc, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	fi, err := f.Stat()
	if err != nil {
		f.Close()
		return nil, err
	}

	// Citim primele 8 bytes: lungimea header-ului (uint64 LE).
	var hdrLenBuf [8]byte
	if _, err := io.ReadFull(f, hdrLenBuf[:]); err != nil {
		f.Close()
		return nil, fmt.Errorf("citire lungime header: %w", err)
	}
	hdrLen := binary.LittleEndian.Uint64(hdrLenBuf[:])
	if hdrLen == 0 || hdrLen > 1<<30 {
		f.Close()
		return nil, fmt.Errorf("lungime header neplausibilă: %d", hdrLen)
	}

	hdrBuf := make([]byte, hdrLen)
	if _, err := io.ReadFull(f, hdrBuf); err != nil {
		f.Close()
		return nil, fmt.Errorf("citire header JSON: %w", err)
	}

	// Parsăm generic pentru a separa __meta__ de tensori.
	var all map[string]json.RawMessage
	if err := json.Unmarshal(hdrBuf, &all); err != nil {
		f.Close()
		return nil, fmt.Errorf("parse header JSON: %w", err)
	}

	tensors := make(map[string]TensorMeta)
	var meta json.RawMessage
	for k, v := range all {
		if k == "__meta__" || k == "__metadata__" {
			meta = v
			continue
		}
		var tm TensorMeta
		if err := json.Unmarshal(v, &tm); err != nil {
			f.Close()
			return nil, fmt.Errorf("parse tensor %q: %w", k, err)
		}
		tensors[k] = tm
	}

	return &FileDesc{
		Path:       path,
		Header:     tensors,
		Meta:       map[string]json.RawMessage{"__meta__": meta, "__metadata__": meta},
		Size:       fi.Size(),
		DataOffset: 8 + int64(hdrLen),
		f:          f,
	}, nil
}

// Close închide fișierul.
func (fd *FileDesc) Close() error {
	if fd.f != nil {
		return fd.f.Close()
	}
	return nil
}

// TensorNames returnează sorted lista numelor tensori.
func (fd *FileDesc) TensorNames() []string {
	names := make([]string, 0, len(fd.Header))
	for n := range fd.Header {
		names = append(names, n)
	}
	sort.Strings(names)
	return names
}

// ReadTensor citște datele brute ale unui tensor din fișier.
// Dacă length <= 0 citește între data_offsets[0] și data_offsets[1].
func (fd *FileDesc) ReadTensor(name string) (*Tensor, error) {
	meta, ok := fd.Header[name]
	if !ok {
		return nil, fmt.Errorf("tensor %q negăsit în header", name)
	}

	base := fd.DataOffset
	var start, end int64
	switch len(meta.DataOffsets) {
	case 0:
		return nil, fmt.Errorf("tensor %q fără data_offsets", name)
	case 1:
		start = base + meta.DataOffsets[0]
		// lungime dedusă din shape * dtype
		var numElem int64 = 1
		for _, d := range meta.Shape {
			numElem *= d
		}
		end = start + numElem*meta.Dtype.SizeInBytes()
	case 2:
		start = base + meta.DataOffsets[0]
		end = base + meta.DataOffsets[1]
	default:
		return nil, fmt.Errorf("tensor %q data_offsets invalid (prea multe valori)", name)
	}

	if start < 0 || end > fd.Size || end <= start {
		return nil, fmt.Errorf("tensor %q offseturi în afara fișierului: [%d,%d], size=%d", name, start, end, fd.Size)
	}

	data := make([]byte, end-start)
	if _, err := fd.f.ReadAt(data, start); err != nil {
		return nil, fmt.Errorf("citire tensor %q: %w", name, err)
	}

	return &Tensor{
		Name:   name,
		Dtype:  meta.Dtype,
		Shape:  meta.Shape,
		Data:   data,
		Offset: start,
		Length: end - start,
	}, nil
}

// ReadTensorF32 citște un tensor și îl convertește la []float32 (F32 sau F16/BF16).
func (fd *FileDesc) ReadTensorF32(name string) ([]float32, error) {
	t, err := fd.ReadTensor(name)
	if err != nil {
		return nil, err
	}
	switch t.Dtype {
	case F32:
		return bytesToF32(t.Data), nil
	case F16:
		return f16DataToF32(t.Data), nil
	case BF16:
		return bf16ToF32(t.Data), nil
	default:
		return nil, fmt.Errorf("tensor %q dtype %s neîn suport pentru citire F32", name, t.Dtype)
	}
}

// ReadTensorI64 citște un tensor ca []int64 (pentru merges / vocab auxiliare).
func (fd *FileDesc) ReadTensorI64(name string) ([]int64, error) {
	t, err := fd.ReadTensor(name)
	if err != nil {
		return nil, err
	}
	if t.Dtype != I64 {
		return nil, fmt.Errorf("tensor %q nu este I64 (e %s)", name, t.Dtype)
	}
	return bytesToI64(t.Data), nil
}

// VerifySize verifică că suma lungimilor tensori nu depășește dimensiunea fișierului.
func (fd *FileDesc) VerifySize() error {
	var total int64
	for _, m := range fd.Header {
		end := fd.DataOffset + m.DataOffsets[len(m.DataOffsets)-1]
		if end > total {
			total = end
		}
	}
	if total > fd.Size {
		return fmt.Errorf("tensori depășesc fișierul: %d > %d", total, fd.Size)
	}
	return nil
}

// ---- conversii de bytes ----

func bytesToF32(data []byte) []float32 {
	n := len(data) / 4
	out := make([]float32, n)
	for i := 0; i < n; i++ {
		out[i] = float32FromBytes(data[i*4:])
	}
	return out
}

func float32FromBytes(b []byte) float32 {
	return *(*float32)(unsafe.Pointer(&b[0]))
}

func f16DataToF32(data []byte) []float32 {
	n := len(data) / 2
	out := make([]float32, n)
	for i := 0; i < n; i++ {
		out[i] = f16ToF32(binary.LittleEndian.Uint16(data[i*2:]))
	}
	return out
}

// f16ToF32 convertește IEEE-754 half precision la single precision.
func f16ToF32(bits uint16) float32 {
	s := int32(bits>>15) << 31
	e := int32((bits >> 10) & 0x1f)
	m := uint32(bits & 0x3ff)

	if e == 0 {
		if m == 0 {
			return math.Float32frombits(uint32(s))
		}
		// denormal: exponent 0, mantissa la shift 13
		return math.Float32frombits(uint32(s) | m<<13)
	}
	if e == 31 {
		if m == 0 {
			return math.Float32frombits(uint32(s) | 0x7f800000)
		}
		return math.Float32frombits(uint32(s) | 0x7f800000 | m<<13)
	}
	em := e - 15 + 127
	return math.Float32frombits(uint32(s) | uint32(em)<<23 | m<<13)
}

// bf16ToF32 convertește bfloat16 la float32 (shift la stânga cu 16 bits).
func bf16ToF32(data []byte) []float32 {
	n := len(data) / 2
	out := make([]float32, n)
	for i := 0; i < n; i++ {
		bits := uint32(binary.LittleEndian.Uint16(data[i*2:])) << 16
		out[i] = *(*float32)(unsafe.Pointer(&bits))
	}
	return out
}

func bytesToI64(data []byte) []int64 {
	n := len(data) / 8
	out := make([]int64, n)
	for i := 0; i < n; i++ {
		out[i] = int64(binary.LittleEndian.Uint64(data[i*8:]))
	}
	return out
}

// EnsureNotDir verifică că calea nu este un director.
func EnsureNotDir(path string) error {
	fi, err := os.Stat(path)
	if err != nil {
		return err
	}
	if fi.IsDir() {
		return errors.New("calea este un director, nu un fișier safetensors")
	}
	return nil
}

// ListSafetensors returnează fișierele .safetensors dintr-un director.
func ListSafetensors(dir string) ([]string, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	var out []string
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		if strings.HasSuffix(e.Name(), ".safetensors") {
			out = append(out, filepath.Join(dir, e.Name()))
		}
	}
	sort.Strings(out)
	return out, nil
}
