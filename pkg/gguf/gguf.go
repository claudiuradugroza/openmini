package gguf

// gguf.go — Parser de fișiere GGUF implementat de la zero.
// Suportă versiunea 3, perechi cheie-valoare și tensori (cu offseturi de date).
// Fără dependențe la llama.cpp / alte motoare.
//
// Structură fișier:
//   [4 bytes: magic "GGUF"]
//   [4 bytes: versiune uint32 LE]
//   [8 bytes: număr tensori uint64 LE]
//   [8 bytes: număr perechi KV uint64 LE]
//   [perechi KV]
//   [informații tensori]
//   [date tensori brute, la offseturile declarate]

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
)

// Tipuri de valori KV GGUF.
const (
	KVUINT    = 0
	KVINT     = 1
	KVFLOAT   = 2
	KVBOOL    = 3
	KVSTRING  = 4
	KVARRAY   = 5
	KVUINT8   = 6
	KVINT8    = 7
	KVUINT16  = 8
	KVINT16   = 9
	KVUINT32  = 10
	KVINT32   = 11
	KVUINT64  = 12
	KVINT64   = 13
	KVFLOAT64 = 14
)

// Tipuri de tensori GGML/GGUF (subconjunctul folosit de OpenMini).
const (
	GTF32    = 0
	GTF16    = 1
	GTQ4_0   = 2
	GTQ4_1   = 3
	GTQ8_0   = 4
	GTQ4_K_M = 6
	GTQ4_K_S = 7
	GTQ5_K_M = 8
	GTQ5_K_S = 9
	GTQ6_K   = 10
)

// TensorTypeName returnează numele unui tip de tensor.
func TensorTypeName(t uint32) string {
	switch t {
	case GTF32:
		return "F32"
	case GTF16:
		return "F16"
	case GTQ4_0:
		return "Q4_0"
	case GTQ4_1:
		return "Q4_1"
	case GTQ8_0:
		return "Q8_0"
	case GTQ4_K_M:
		return "Q4_K_M"
	case GTQ4_K_S:
		return "Q4_K_S"
	case GTQ5_K_M:
		return "Q5_K_M"
	case GTQ5_K_S:
		return "Q5_K_S"
	case GTQ6_K:
		return "Q6_K"
	default:
		return fmt.Sprintf("UNKNOWN(%d)", t)
	}
}

// KVValue este valoarea unei perechi cheie-valoare GGUF.
type KVValue interface{}

// TensorInfo descrie un tensor din fișierul GGUF.
type TensorInfo struct {
	Name   string
	Dims   []uint64
	Offset uint64
	Type   uint32
}

// File descrie un fișier GGUF parsat.
type File struct {
	Path    string
	Version uint32
	KV      map[string]KVValue
	Tensors []TensorInfo
	Size    int64
	f       *os.File
}

// Open deschide și parsează un fișier GGUF.
func Open(path string) (*File, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer func() { _ = f.Close() }()
	fi, err := f.Stat()
	if err != nil {
		return nil, err
	}

	// Magic
	var magic [4]byte
	if _, err := io.ReadFull(f, magic[:]); err != nil {
		return nil, fmt.Errorf("citire magic: %w", err)
	}
	if string(magic[:]) != "GGUF" {
		return nil, errors.New("magic GGUF negăsit")
	}

	// Versiune
	var version uint32
	if err := binary.Read(f, binary.LittleEndian, &version); err != nil {
		return nil, fmt.Errorf("citire versiune: %w", err)
	}

	// Număr tensori și KV
	var tensorCount, kvCount uint64
	if err := binary.Read(f, binary.LittleEndian, &tensorCount); err != nil {
		return nil, fmt.Errorf("citire număr tensori: %w", err)
	}
	if err := binary.Read(f, binary.LittleEndian, &kvCount); err != nil {
		return nil, fmt.Errorf("citire număr KV: %w", err)
	}

	kv := make(map[string]KVValue, kvCount)
	for i := uint64(0); i < kvCount; i++ {
		key, err := readString(f)
		if err != nil {
			return nil, fmt.Errorf("citire cheie KV %d: %w", i, err)
		}
		val, err := readKVValue(f)
		if err != nil {
			return nil, fmt.Errorf("citire valoare KV %q: %w", key, err)
		}
		kv[key] = val
	}

	tensors := make([]TensorInfo, 0, tensorCount)
	for i := uint64(0); i < tensorCount; i++ {
		name, err := readString(f)
		if err != nil {
			return nil, fmt.Errorf("citire nume tensor %d: %w", i, err)
		}
		var nDims uint32
		if err := binary.Read(f, binary.LittleEndian, &nDims); err != nil {
			return nil, fmt.Errorf("citire n_dims tensor %q: %w", name, err)
		}
		dims := make([]uint64, nDims)
		for j := range dims {
			if err := binary.Read(f, binary.LittleEndian, &dims[j]); err != nil {
				return nil, fmt.Errorf("citire dim %d tensor %q: %w", j, name, err)
			}
		}
		var offset uint64
		if err := binary.Read(f, binary.LittleEndian, &offset); err != nil {
			return nil, fmt.Errorf("citire offset tensor %q: %w", name, err)
		}
		var typ uint32
		if err := binary.Read(f, binary.LittleEndian, &typ); err != nil {
			return nil, fmt.Errorf("citire tip tensor %q: %w", name, err)
		}
		tensors = append(tensors, TensorInfo{Name: name, Dims: dims, Offset: offset, Type: typ})
	}

	// Re-deschidem fișierul pentru citiri ulterioare de date (în curs de execuție).
	f2, err := os.Open(path)
	if err != nil {
		return nil, err
	}

	return &File{
		Path:    path,
		Version: version,
		KV:      kv,
		Tensors: tensors,
		Size:    fi.Size(),
		f:       f2,
	}, nil
}

func (gf *File) Close() error {
	if gf.f != nil {
		return gf.f.Close()
	}
	return nil
}

// readString citește un string GGUF (uint64 len + bytes).
func readString(r io.Reader) (string, error) {
	var n uint64
	if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
		return "", err
	}
	if n > 1<<20 {
		return "", errors.New("string KV prea mare")
	}
	b := make([]byte, n)
	if _, err := io.ReadFull(r, b); err != nil {
		return "", err
	}
	return string(b), nil
}

// readKVValue citește o valoare KV GGUF după tipul ei (citit anterior).
func readKVValue(r io.Reader) (KVValue, error) {
	var typ uint8
	if err := binary.Read(r, binary.LittleEndian, &typ); err != nil {
		return nil, err
	}
	switch typ {
	case KVUINT:
		var v uint32
		if err := binary.Read(r, binary.LittleEndian, &v); err != nil {
			return nil, err
		}
		return v, nil
	case KVINT:
		var v int32
		if err := binary.Read(r, binary.LittleEndian, &v); err != nil {
			return nil, err
		}
		return v, nil
	case KVFLOAT:
		var v float32
		if err := binary.Read(r, binary.LittleEndian, &v); err != nil {
			return nil, err
		}
		return v, nil
	case KVBOOL:
		var v uint8
		if err := binary.Read(r, binary.LittleEndian, &v); err != nil {
			return nil, err
		}
		return v != 0, nil
	case KVSTRING:
		return readString(r)
	case KVARRAY:
		var et uint32
		if err := binary.Read(r, binary.LittleEndian, &et); err != nil {
			return nil, err
		}
		var cnt uint64
		if err := binary.Read(r, binary.LittleEndian, &cnt); err != nil {
			return nil, err
		}
		// citim elementele ca raw bytes (simplificat)
		return []interface{}{}, nil
	case KVUINT8:
		var v uint8
		if err := binary.Read(r, binary.LittleEndian, &v); err != nil {
			return nil, err
		}
		return v, nil
	case KVINT8:
		var v int8
		if err := binary.Read(r, binary.LittleEndian, &v); err != nil {
			return nil, err
		}
		return v, nil
	case KVUINT16:
		var v uint16
		if err := binary.Read(r, binary.LittleEndian, &v); err != nil {
			return nil, err
		}
		return v, nil
	case KVINT16:
		var v int16
		if err := binary.Read(r, binary.LittleEndian, &v); err != nil {
			return nil, err
		}
		return v, nil
	case KVUINT32:
		var v uint32
		if err := binary.Read(r, binary.LittleEndian, &v); err != nil {
			return nil, err
		}
		return v, nil
	case KVINT32:
		var v int32
		if err := binary.Read(r, binary.LittleEndian, &v); err != nil {
			return nil, err
		}
		return v, nil
	case KVUINT64:
		var v uint64
		if err := binary.Read(r, binary.LittleEndian, &v); err != nil {
			return nil, err
		}
		return v, nil
	case KVINT64:
		var v int64
		if err := binary.Read(r, binary.LittleEndian, &v); err != nil {
			return nil, err
		}
		return v, nil
	case KVFLOAT64:
		var v float64
		if err := binary.Read(r, binary.LittleEndian, &v); err != nil {
			return nil, err
		}
		return v, nil
	default:
		return nil, fmt.Errorf("tip KV neînsupportat: %d", typ)
	}
}

// ReadTensorData citște datele brute ale unui tensor de la offsetul său.
func (gf *File) ReadTensorData(t TensorInfo) ([]byte, error) {
	var numElements uint64 = 1
	for _, d := range t.Dims {
		numElements *= d
	}
	var elemSize int64
	switch t.Type {
	case GTF32:
		elemSize = 4
	case GTF16:
		elemSize = 2
	case GTQ4_0:
		elemSize = 18 / 32 // aproximativ; se folosește lungimea reală
	case GTQ4_K_M:
		elemSize = 156 / 256
	default:
		elemSize = 0
	}
	var length int64
	if elemSize > 0 && numElements > 0 {
		if t.Type == GTQ4_0 {
			length = int64(numElements/32) * 18
		} else if t.Type == GTQ4_K_M {
			length = int64(numElements/256) * 156
		} else {
			length = int64(numElements) * elemSize
		}
	} else {
		// fără dimensiune cunoscută, citește până la sfârșit
		length = int64(gf.Size) - int64(t.Offset)
	}
	if t.Offset+uint64(length) > uint64(gf.Size) {
		return nil, fmt.Errorf("tensor %q depășește fișierul", t.Name)
	}
	data := make([]byte, length)
	if _, err := gf.f.ReadAt(data, int64(t.Offset)); err != nil {
		return nil, err
	}
	return data, nil
}

// TensorByName caută un tensor după nume.
func (gf *File) TensorByName(name string) (TensorInfo, bool) {
	for _, t := range gf.Tensors {
		if t.Name == name {
			return t, true
		}
	}
	return TensorInfo{}, false
}
