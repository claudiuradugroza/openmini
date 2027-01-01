package moe

// stream.go — I/O unbuffered pentru streaming de experți de pe SSD (Windows).
// Folosește CreateFileW cu FILE_FLAG_NO_BUFFERING, citiri aliniate la 4096
// și buffer alocat cu VirtualAlloc. Este specific Windows (ținta proiectului).

import (
	"fmt"
	"os"
	"syscall"
	"unsafe"
)

const (
	fileFlagNoBuffering = 0x80000000
	genericRead         = 0x80000000
	fileShareRead       = 0x00000001
	openExisting        = 3
	sectorSize          = 4096
	invalidHandle       = ^uintptr(0)

	memCommit   = 0x00001000
	memReserve  = 0x00002000
	pageReadWrite = 0x04
	memRelease  = 0x00008000
)

var (
	kernel32             = syscall.NewLazyDLL("kernel32.dll")
	procCreateFileW      = kernel32.NewProc("CreateFileW")
	procReadFile         = kernel32.NewProc("ReadFile")
	procSetFilePointerEx = kernel32.NewProc("SetFilePointerEx")
	procVirtualAlloc     = kernel32.NewProc("VirtualAlloc")
	procVirtualFree      = kernel32.NewProc("VirtualFree")
	procCloseHandle      = kernel32.NewProc("CloseHandle")
)

// OpenUnbuffered deschide un fișier pentru citiri unbuffered (no buffering).
func OpenUnbuffered(path string) (*os.File, error) {
	ptr, err := syscall.UTF16PtrFromString(path)
	if err != nil {
		return nil, err
	}
	// CreateFileW are 7 parametri → Syscall12 (restul zero).
	h, _, errno := syscall.Syscall12(procCreateFileW.Addr(), 12,
		uintptr(unsafe.Pointer(ptr)),
		uintptr(genericRead),
		uintptr(fileShareRead),
		0,
		uintptr(openExisting),
		uintptr(fileFlagNoBuffering),
		0,
		0, 0, 0, 0, 0,
	)
	if h == invalidHandle {
		return nil, fmt.Errorf("CreateFileW %s: %w", path, errno)
	}
	f := os.NewFile(h, path)
	return f, nil
}

// AlignedAlloc alocă un buffer aliniat la sectorSize (VirtualAlloc).
func AlignedAlloc(size int) (unsafe.Pointer, error) {
	allocSize := alignUp(int64(size), int64(sectorSize))
	addr, _, errno := syscall.Syscall6(procVirtualAlloc.Addr(), 6,
		0,
		uintptr(allocSize),
		uintptr(memCommit|memReserve),
		uintptr(pageReadWrite),
		0, 0,
	)
	if addr == 0 {
		return nil, fmt.Errorf("VirtualAlloc: %w", errno)
	}
	return unsafe.Pointer(addr), nil
}

// AlignedFree eliberează un buffer alocat cu AlignedAlloc.
func AlignedFree(ptr unsafe.Pointer) {
	syscall.Syscall6(procVirtualFree.Addr(), 6,
		uintptr(ptr),
		0,
		uintptr(memRelease),
		0, 0, 0,
	)
}

// ReadAtUnbuffered citește `length` de la `offset`, citind blocuri aliniate
// la sectorSize și returnând doar byte-urile solicitate.
func ReadAtUnbuffered(f *os.File, offset int64, length int) ([]byte, error) {
	if length <= 0 {
		return nil, nil
	}
	start := alignDown(offset, sectorSize)
	end := alignUp(offset+int64(length), sectorSize)
	readLen := int(end - start)

	bufPtr, err := AlignedAlloc(readLen)
	if err != nil {
		return nil, err
	}
	defer AlignedFree(bufPtr)

	// Citire cu OVERLAPPED la offsetul aliniat.
	var ov syscall.Overlapped
	ov.Offset = uint32(start & 0xffffffff)
	ov.OffsetHigh = uint32((start >> 32) & 0xffffffff)

	var nread uint32
	r, _, errno := syscall.Syscall6(procReadFile.Addr(), 5,
		f.Fd(),
		uintptr(bufPtr),
		uintptr(readLen),
		uintptr(unsafe.Pointer(&nread)),
		uintptr(unsafe.Pointer(&ov)),
		0,
	)
	if r == 0 {
		return nil, fmt.Errorf("ReadFile: %w", errno)
	}

	out := make([]byte, length)
	src := (*[1 << 30]byte)(bufPtr)[:readLen]
	copy(out, src[int(offset-start):])
	return out, nil
}

func alignUp(v, align int64) int64 {
	return (v + align - 1) / align * align
}

func alignDown(v, align int64) int64 {
	return v / align * align
}
