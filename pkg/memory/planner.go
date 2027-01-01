package memory

// planner.go — Planificator de memorie pentru OpenMini.
// Citește RAM-ul disponibil (GlobalMemoryStatusEx, Windows) și alocă automat:
// greutăți, KV cache, expert cache, cu o marjă de siguranță de 20%.

import (
	"fmt"
	"syscall"
	"unsafe"
)

// MemoryStatus conține informații despre memorie (în bytes).
type MemoryStatus struct {
	TotalPhys     uint64
	AvailPhys     uint64
	TotalPageFile uint64
	AvailPageFile uint64
	TotalVirtual  uint64
	AvailVirtual  uint64
	MemoryLoad    uint32 // procent
}

// ReadMemoryStatus citește starea memoriei via GlobalMemoryStatusEx.
func ReadMemoryStatus() (*MemoryStatus, error) {
	kernel32 := syscall.NewLazyDLL("kernel32.dll")
	proc := kernel32.NewProc("GlobalMemoryStatusEx")

	var ms memoryStatusEx
	ms.dwLength = uint32(unsafe.Sizeof(ms))
	r, _, _ := syscall.Syscall(proc.Addr(), 1, uintptr(unsafe.Pointer(&ms)), 0, 0)
	if r == 0 {
		return nil, fmt.Errorf("GlobalMemoryStatusEx eșuat")
	}
	return &MemoryStatus{
		TotalPhys:     ms.ullTotalPhys,
		AvailPhys:     ms.ullAvailPhys,
		TotalPageFile: ms.ullTotalPageFile,
		AvailPageFile: ms.ullAvailPageFile,
		TotalVirtual:  ms.ullTotalVirtual,
		AvailVirtual:  ms.ullAvailVirtual,
		MemoryLoad:    ms.dwMemoryLoad,
	}, nil
}

type memoryStatusEx struct {
	dwLength                uint32
	dwMemoryLoad            uint32
	ullTotalPhys            uint64
	ullAvailPhys            uint64
	ullTotalPageFile        uint64
	ullAvailPageFile        uint64
	ullTotalVirtual         uint64
	ullAvailVirtual         uint64
	ullAvailExtendedVirtual uint64
}

// Plan calculează alocarea memoriei.
// weightsBytes: dimensiunea greutăților (bytes)
// maxSeq, numKVHeads, headDim: pentru KV cache (F16: 2 bytes/element; Q8_0: ~1.06 bytes/element)
// expertCacheMB: buget cache experți (MB)
// margin: marjă de siguranță (default 0.20 = 20%)
// Returnează disponibilul pentru KV cache și expert cache, sau eroare dacă nu încape.
type Plan struct {
	AvailableRAM     uint64
	WeightsBytes     uint64
	KVCacheBytes     uint64 // F16
	KVCacheQ8Bytes   uint64
	ExpertCacheBytes uint64
	MarginBytes      uint64
	FitsF16          bool
	FitsQ8           bool
}

func PlanMemory(weightsBytes uint64, maxSeq, numKVHeads, headDim int, expertCacheMB int64) (*Plan, error) {
	ms, err := ReadMemoryStatus()
	if err != nil {
		return nil, err
	}
	avail := ms.AvailPhys
	if avail == 0 {
		avail = ms.TotalPhys // fallback conservative
	}

	kvElem := int64(maxSeq) * int64(numKVHeads) * int64(headDim)
	kvF16 := uint64(kvElem * 2) // K+V? Actually per element; we store K and V separately.
	// K și V: 2 * kvElem * 2 bytes
	kvF16 = uint64(kvElem * 2 * 2)
	kvQ8 := uint64(kvElem * 2 * 1) // aproximativ 1 byte/element Q8 (ignorând scale-uri)
	expertCache := uint64(expertCacheMB) * 1024 * 1024

	margin := uint64(float64(avail) * 0.20)

	p := &Plan{
		AvailableRAM:     avail,
		WeightsBytes:     weightsBytes,
		KVCacheBytes:     kvF16,
		KVCacheQ8Bytes:   kvQ8,
		ExpertCacheBytes: expertCache,
		MarginBytes:      margin,
	}

	usedF16 := weightsBytes + kvF16 + expertCache
	usedQ8 := weightsBytes + kvQ8 + expertCache
	p.FitsF16 = usedF16+margin <= avail
	p.FitsQ8 = usedQ8+margin <= avail
	return p, nil
}
