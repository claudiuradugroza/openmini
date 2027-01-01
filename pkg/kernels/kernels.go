// Package kernels expune kernel-urile C (AVX2) către motorul Go.
//
// Comunicarea cu kernel-urile se face printr-un subprocess care vorbește
// JSON-lines pe stdin/stdout (izolare la crash: un crash în kernel nu omoară
// motorul principal). Pentru apeluri directe (în proces) există wrapper-ul cgo
// în kernels.go.

package kernels

// KernelRequest este o cerere trimisă subprocess-ului de kernel.
type KernelRequest struct {
	Op   string                 `json:"op"`
	Args map[string]interface{} `json:"args"`
}

// KernelResponse este răspunsul subprocess-ului de kernel.
type KernelResponse struct {
	ID     string                 `json:"id"`
	Ok     bool                   `json:"ok"`
	Result map[string]interface{} `json:"result,omitempty"`
	Error  string                 `json:"error,omitempty"`
}
