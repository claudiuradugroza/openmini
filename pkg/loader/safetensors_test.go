package loader

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func float32ToBytes(v float32) []byte {
	b := make([]byte, 4)
	binary.LittleEndian.PutUint32(b, math.Float32bits(v))
	return b
}

func f32to16(v float32) []byte {
	bits := math.Float32bits(v)
	s := bits >> 31
	e := (bits >> 23) & 0xff
	m := bits & 0x7fffff
	var h uint16
	h |= uint16(s) << 15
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
	b := make([]byte, 2)
	binary.LittleEndian.PutUint16(b, h)
	return b
}

func int64ToBytes(v int64) []byte {
	b := make([]byte, 8)
	binary.LittleEndian.PutUint64(b, uint64(v))
	return b
}

func writeTestSafetensors(t *testing.T, dir string) string {
	t.Helper()

	tensors := map[string]TensorMeta{
		"w_f32": {Dtype: F32, Shape: []int64{2, 2}, DataOffsets: []int64{0, 16}},
		"w_f16": {Dtype: F16, Shape: []int64{2, 2}, DataOffsets: []int64{16, 24}},
		"w_i64": {Dtype: I64, Shape: []int64{3}, DataOffsets: []int64{24, 48}},
	}

	header := map[string]json.RawMessage{}
	for name, m := range tensors {
		b, _ := json.Marshal(m)
		header[name] = b
	}
	metaB, _ := json.Marshal(map[string]string{"format": "pt"})
	header["__meta__"] = metaB

	headerBytes, _ := json.Marshal(header)
	hdrLen := make([]byte, 8)
	binary.LittleEndian.PutUint64(hdrLen, uint64(len(headerBytes)))

	// date brute
	var data []byte
	// w_f32: 4 float32 = 16 bytes
	f32s := []float32{0.5, -0.25, 1.0, 2.0}
	for _, v := range f32s {
		data = append(data, float32ToBytes(v)...)
	}
	// w_f16: 4 float16 = 8 bytes
	f16s := []float32{0.5, 1.0, -1.0, 0.0}
	for _, v := range f16s {
		data = append(data, f32to16(v)...)
	}
	// w_i64: 3 int64 = 24 bytes
	i64s := []int64{7, 8, 9}
	for _, v := range i64s {
		data = append(data, int64ToBytes(v)...)
	}

	path := filepath.Join(dir, "test.safetensors")
	f, err := os.Create(path)
	if err != nil {
		t.Fatalf("create: %v", err)
	}
	if _, err := f.Write(hdrLen); err != nil {
		f.Close()
		t.Fatalf("write hdrlen: %v", err)
	}
	if _, err := f.Write(headerBytes); err != nil {
		f.Close()
		t.Fatalf("write header: %v", err)
	}
	if _, err := f.Write(data); err != nil {
		f.Close()
		t.Fatalf("write data: %v", err)
	}
	f.Close()
	return path
}

func TestLoaderReadTensorF32(t *testing.T) {
	dir := t.TempDir()
	path := writeTestSafetensors(t, dir)

	fd, err := Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer fd.Close()

	if err := fd.VerifySize(); err != nil {
		t.Fatalf("VerifySize: %v", err)
	}

	names := fd.TensorNames()
	if len(names) != 3 {
		t.Fatalf("tensor names = %v, want 3", names)
	}

	tv, err := fd.ReadTensorF32("w_f32")
	if err != nil {
		t.Fatalf("ReadTensorF32 w_f32: %v", err)
	}
	want := []float32{0.5, -0.25, 1.0, 2.0}
	if len(tv) != len(want) {
		t.Fatalf("w_f32 len = %d", len(tv))
	}
	for i := range want {
		if tv[i] != want[i] {
			t.Fatalf("w_f32[%d] = %f, want %f", i, tv[i], want[i])
		}
	}
}

func TestLoaderReadTensorF16(t *testing.T) {
	dir := t.TempDir()
	path := writeTestSafetensors(t, dir)

	fd, err := Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer fd.Close()

	tv, err := fd.ReadTensorF32("w_f16")
	if err != nil {
		t.Fatalf("ReadTensorF32 w_f16: %v", err)
	}
	want := []float32{0.5, 1.0, -1.0, 0.0}
	if len(tv) != len(want) {
		t.Fatalf("w_f16 len = %d", len(tv))
	}
	for i := range want {
		if math.Abs(float64(tv[i]-want[i])) > 1e-3 {
			t.Fatalf("w_f16[%d] = %f, want %f", i, tv[i], want[i])
		}
	}
}

func TestLoaderReadTensorI64(t *testing.T) {
	dir := t.TempDir()
	path := writeTestSafetensors(t, dir)

	fd, err := Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer fd.Close()

	tv, err := fd.ReadTensorI64("w_i64")
	if err != nil {
		t.Fatalf("ReadTensorI64: %v", err)
	}
	want := []int64{7, 8, 9}
	if len(tv) != len(want) {
		t.Fatalf("w_i64 len = %d", len(tv))
	}
	for i := range want {
		if tv[i] != want[i] {
			t.Fatalf("w_i64[%d] = %d, want %d", i, tv[i], want[i])
		}
	}
}

func TestLoaderMissingTensor(t *testing.T) {
	dir := t.TempDir()
	path := writeTestSafetensors(t, dir)

	fd, err := Open(path)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer fd.Close()

	if _, err := fd.ReadTensor("nonexistent"); err == nil {
		t.Fatal("expected error for missing tensor")
	}
}
