package gpu

// gpu.go — Backend GPU opțional (DirectCompute / Vulkan), doar pentru layere
// dense (attenție, expert shared), NUĂNȚI pentru experți MoE.
// Implementat de la zero; este un scaffold pentru Windows 10/11.
// Fără llama.cpp / alte motoare.

import (
	"errors"
)

// Backend descrie un accelerator GPU.
type Backend interface {
	Name() string
	Available() bool
	MatMul(a, b []float32, M, K, N int) ([]float32, error)
	RMSNorm(x, weight []float32, eps float32) ([]float32, error)
	Close() error
}

// CPUBackend este un "backend" fictiv care delegă la CPU (fallback sigur).
type CPUBackend struct{}

func (CPUBackend) Name() string    { return "cpu" }
func (CPUBackend) Available() bool { return true }
func (CPUBackend) MatMul(a, b []float32, M, K, N int) ([]float32, error) {
	return nil, errors.New("cpu: folosiți kernel-urile C (pkg/kernels)")
}
func (CPUBackend) RMSNorm(x, weight []float32, eps float32) ([]float32, error) {
	return nil, errors.New("cpu: folosiți kernel-urile C (pkg/kernels)")
}
func (CPUBackend) Close() error { return nil }

// DirectComputeBackend este un scaffold pentru DirectCompute (Windows).
// Nu este implementat în MVP (fără GPU).
type DirectComputeBackend struct{}

func (DirectComputeBackend) Name() string    { return "directcompute" }
func (DirectComputeBackend) Available() bool { return false }
func (DirectComputeBackend) MatMul(a, b []float32, M, K, N int) ([]float32, error) {
	return nil, errors.New("directcompute: nu este implementat în MVP (CPU-only)")
}
func (DirectComputeBackend) RMSNorm(x, weight []float32, eps float32) ([]float32, error) {
	return nil, errors.New("directcompute: nu este implementat în MVP (CPU-only)")
}
func (DirectComputeBackend) Close() error { return nil }

// VulkanBackend este un scaffold pentru Vulkan (cross-platform).
type VulkanBackend struct{}

func (VulkanBackend) Name() string    { return "vulkan" }
func (VulkanBackend) Available() bool { return false }
func (VulkanBackend) MatMul(a, b []float32, M, K, N int) ([]float32, error) {
	return nil, errors.New("vulkan: nu este implementat în MVP (CPU-only)")
}
func (VulkanBackend) RMSNorm(x, weight []float32, eps float32) ([]float32, error) {
	return nil, errors.New("vulkan: nu este implementat în MVP (CPU-only)")
}
func (VulkanBackend) Close() error { return nil }

// SelectBackend alege un backend disponibil (CPU ca fallback sigur).
func SelectBackend(preferred string) (Backend, error) {
	switch preferred {
	case "directcompute":
		b := DirectComputeBackend{}
		if b.Available() {
			return b, nil
		}
	case "vulkan":
		b := VulkanBackend{}
		if b.Available() {
			return b, nil
		}
	}
	return CPUBackend{}, nil
}
