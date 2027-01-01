package kernels

import (
	"math"
	"testing"
)

func refSwiGLU(x []float32, inDim, hiddenDim int, gateW, upW, downW []float32) []float32 {
	act := make([]float32, hiddenDim)
	for i := 0; i < hiddenDim; i++ {
		var g, u float32
		for k := 0; k < inDim; k++ {
			g += x[k] * gateW[i*inDim+k]
			u += x[k] * upW[i*inDim+k]
		}
		act[i] = (g / (1 + float32(math.Exp(-float64(g))))) * u
	}
	out := make([]float32, inDim)
	for j := 0; j < inDim; j++ {
		var acc float32
		for i := 0; i < hiddenDim; i++ {
			acc += act[i] * downW[j*hiddenDim+i]
		}
		out[j] = acc
	}
	return out
}

func TestSwiGLUMatchesReference(t *testing.T) {
	inDim, hiddenDim := 5, 3
	x := []float32{0.5, -1.2, 2.0, 0.3, -0.7}
	gateW := make([]float32, hiddenDim*inDim)
	upW := make([]float32, hiddenDim*inDim)
	downW := make([]float32, inDim*hiddenDim)
	for i := range gateW {
		gateW[i] = float32(math.Sin(float64(i+1))) * 0.3
		upW[i] = float32(math.Cos(float64(i+2))) * 0.4
		downW[i] = float32(math.Sin(float64(i+3))) * 0.2
	}
	got, err := SwiGLU(x, inDim, hiddenDim, gateW, upW, downW)
	if err != nil {
		t.Fatal(err)
	}
	want := refSwiGLU(x, inDim, hiddenDim, gateW, upW, downW)
	maxd := float32(0)
	for i := range want {
		if d := float32(math.Abs(float64(got[i] - want[i]))); d > maxd {
			maxd = d
		}
	}
	if maxd > 1e-4 {
		t.Fatalf("SwiGLU mismatch: max diff %v, got %v want %v", maxd, got, want)
	}
}
