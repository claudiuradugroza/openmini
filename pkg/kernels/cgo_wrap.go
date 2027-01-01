package kernels

// #cgo CFLAGS: -march=haswell -O2 -g -Wall
// #cgo windows CFLAGS: -march=haswell -O2 -g -Wall
// #include <math.h>
// #include <stdlib.h>
// #include <string.h>
//
// void matmul_f32(float *c, const float *a, const float *b, int M, int K, int N) {
//     // Bucle k-j-i: clang -march=haswell -O3 auto-vectorizează AVX2 + FMA.
//     for (int i = 0; i < M; i++) {
//         for (int j = 0; j < N; j++) c[i * N + j] = 0.0f;
//     }
//     for (int i = 0; i < M; i++) {
//         for (int k = 0; k < K; k++) {
//             float av = a[i * K + k];
//             const float *bk = &b[k * N];
//             float *ci = &c[i * N];
//             for (int j = 0; j < N; j++) {
//                 ci[j] += av * bk[j];
//             }
//         }
//     }
// }
//
// void rmsnorm_f32(float *out, const float *x, const float *weight, int n,
//                  float eps) {
//     float sum = 0.0f;
//     for (int i = 0; i < n; i++) sum += x[i] * x[i];
//     float mean = sum / (float)n;
//     float scale = 1.0f / sqrtf(mean + eps);
//     for (int i = 0; i < n; i++) out[i] = weight[i] * x[i] * scale;
// }
//
// static float silu_f32(float x) {
//     return x / (1.0f + expf(-x));
// }
//
// void silu_f32_vec(float *out, const float *x, int n) {
//     for (int i = 0; i < n; i++) out[i] = silu_f32(x[i]);
// }
//
// void rope_f32(float *q, float *k, int n, int hd, int base, int pos) {
//     int i;
//     int half;
//     float theta;
//     float cos_t;
//     float sin_t;
//     int b;
//     half = hd / 2;
//     for (i = 0; i < half; i++) {
//         theta = (float)pos * powf((float)base, -((float)(2 * i) / (float)hd));
//         cos_t = cosf(theta);
//         sin_t = sinf(theta);
//         for (b = 0; b < n; b++) {
//             float *qb;
//             float *kb;
//             float q0, q1;
//             float k0, k1;
//             qb = &q[b * hd];
//             kb = &k[b * hd];
//             q0 = qb[i]; q1 = qb[i + half];
//             k0 = kb[i]; k1 = kb[i + half];
//             qb[i] = q0 * cos_t - q1 * sin_t;
//             qb[i + half] = q0 * sin_t + q1 * cos_t;
//             kb[i] = k0 * cos_t - k1 * sin_t;
//             kb[i + half] = k0 * sin_t + k1 * cos_t;
//         }
//     }
// }
//
// static void softmax_row(float *out, const float *in, int n,
//                         const int *mask) {
//     float maxv = -INFINITY;
//     int i;
//     for (i = 0; i < n; i++) {
//         float v = mask ? (mask[i] ? in[i] : -INFINITY) : in[i];
//         if (v > maxv) maxv = v;
//     }
//     float sum = 0.0f;
//     for (i = 0; i < n; i++) {
//         float v = mask ? (mask[i] ? in[i] : -INFINITY) : in[i];
//         float e = expf(v - maxv);
//         out[i] = e;
//         sum += e;
//     }
//     if (sum <= 0.0f) sum = 1.0f;
//     for (i = 0; i < n; i++) out[i] /= sum;
// }
//
// void attention_f32(float *out, const float *q, const float *k,
//                    const float *v, int n_q, int n_kv, int head_dim,
//                    int n_kv_heads, const int *mask, float scale) {
//     float *scores;
//     float *attn;
//     int i, j, d;
//     scores = (float *)malloc((size_t)n_kv * sizeof(float));
//     attn = (float *)malloc((size_t)n_kv * sizeof(float));
//     if (!scores || !attn) {
//         free(scores);
//         free(attn);
//         return;
//     }
//     for (i = 0; i < n_q; i++) {
//         for (j = 0; j < n_kv; j++) {
//             float acc = 0.0f;
//             for (d = 0; d < head_dim; d++) {
//                 acc += q[i * head_dim + d] * k[j * head_dim + d];
//             }
//             scores[j] = acc * scale;
//         }
//         softmax_row(attn, scores, n_kv, mask);
//         for (d = 0; d < head_dim; d++) {
//             float acc = 0.0f;
//             for (j = 0; j < n_kv; j++) {
//                 acc += attn[j] * v[j * head_dim + d];
//             }
//             out[i * head_dim + d] = acc;
//         }
//     }
//     free(scores);
//     free(attn);
// }
//
// void swiglu_f32(float *out, const float *x, int in_dim, int hidden_dim,
//                 const float *gate_w, const float *up_w,
//                 const float *down_w) {
//     float *act;
//     int i, j, k;
//     act = (float *)malloc((size_t)hidden_dim * sizeof(float));
//     if (!act) {
//         return;
//     }
//     // gate_w/up_w sunt [hidden_dim, in_dim], down_w este [in_dim, hidden_dim].
//     for (i = 0; i < hidden_dim; i++) {
//         float g = 0.0f;
//         float u = 0.0f;
//         const float *gw = gate_w + i * in_dim;
//         const float *uw = up_w + i * in_dim;
//         for (k = 0; k < in_dim; k++) {
//             g += x[k] * gw[k];
//             u += x[k] * uw[k];
//         }
//         act[i] = silu_f32(g) * u;
//     }
//     for (j = 0; j < in_dim; j++) {
//         float acc = 0.0f;
//         const float *dw = down_w + j * hidden_dim;
//         for (i = 0; i < hidden_dim; i++) {
//             acc += act[i] * dw[i];
//         }
//         out[j] = acc;
//     }
//     free(act);
// }
import "C"

import (
	"errors"
	"unsafe"
)

// MatMul efectuează C = A @ B (F32, row-major).
func MatMul(a, b []float32, M, K, N int) ([]float32, error) {
	if len(a) != M*K {
		return nil, errors.New("kernels: dim a mismatch")
	}
	if len(b) != K*N {
		return nil, errors.New("kernels: dim b mismatch")
	}
	c := make([]float32, M*N)
	C.matmul_f32(
		(*C.float)(unsafe.Pointer(&c[0])),
		(*C.float)(unsafe.Pointer(&a[0])),
		(*C.float)(unsafe.Pointer(&b[0])),
		C.int(M), C.int(K), C.int(N),
	)
	return c, nil
}

// RMSNorm efectuează out = weight * x / sqrt(mean(x^2) + eps).
func RMSNorm(x, weight []float32, eps float32) ([]float32, error) {
	if len(x) != len(weight) {
		return nil, errors.New("kernels: rmsnorm dim mismatch")
	}
	out := make([]float32, len(x))
	C.rmsnorm_f32(
		(*C.float)(unsafe.Pointer(&out[0])),
		(*C.float)(unsafe.Pointer(&x[0])),
		(*C.float)(unsafe.Pointer(&weight[0])),
		C.int(len(x)), C.float(eps),
	)
	return out, nil
}

// Silu aplică silu(x) = x * sigmoid(x) pe un vector.
func Silu(x []float32) []float32 {
	out := make([]float32, len(x))
	C.silu_f32_vec(
		(*C.float)(unsafe.Pointer(&out[0])),
		(*C.float)(unsafe.Pointer(&x[0])),
		C.int(len(x)),
	)
	return out
}

// RoPE aplică rotații pe q și k (în loc).
func RoPE(q, k []float32, n, headDim, base, pos int) error {
	if len(q) != n*headDim || len(k) != n*headDim {
		return errors.New("kernels: rope dim mismatch")
	}
	C.rope_f32(
		(*C.float)(unsafe.Pointer(&q[0])),
		(*C.float)(unsafe.Pointer(&k[0])),
		C.int(n), C.int(headDim), C.int(base), C.int(pos),
	)
	return nil
}

// Attention efectuează self-attention causal cu GQA.
func Attention(q, k, v []float32, nQ, nKV, headDim, nKVHeads int,
	mask []int32, scale float32) ([]float32, error) {
	if len(q) != nQ*headDim || len(k) != nKV*headDim || len(v) != nKV*headDim {
		return nil, errors.New("kernels: attention dim mismatch")
	}
	out := make([]float32, nQ*headDim)
	var cMask *C.int
	if mask != nil {
		if len(mask) != nKV {
			return nil, errors.New("kernels: attention mask dim mismatch")
		}
		cMask = (*C.int)(unsafe.Pointer(&mask[0]))
	}
	C.attention_f32(
		(*C.float)(unsafe.Pointer(&out[0])),
		(*C.float)(unsafe.Pointer(&q[0])),
		(*C.float)(unsafe.Pointer(&k[0])),
		(*C.float)(unsafe.Pointer(&v[0])),
		C.int(nQ), C.int(nKV), C.int(headDim), C.int(nKVHeads),
		cMask, C.float(scale),
	)
	return out, nil
}

// SwiGLU aplică SwiGLU MLP.
func SwiGLU(x []float32, inDim, hiddenDim int,
	gateW, upW, downW []float32) ([]float32, error) {
	if len(x) != inDim {
		return nil, errors.New("kernels: swiglu x dim mismatch")
	}
	if len(gateW) != hiddenDim*inDim || len(upW) != hiddenDim*inDim {
		return nil, errors.New("kernels: swiglu gate/up dim mismatch")
	}
	if len(downW) != inDim*hiddenDim {
		return nil, errors.New("kernels: swiglu down dim mismatch")
	}
	out := make([]float32, inDim)
	C.swiglu_f32(
		(*C.float)(unsafe.Pointer(&out[0])),
		(*C.float)(unsafe.Pointer(&x[0])),
		C.int(inDim), C.int(hiddenDim),
		(*C.float)(unsafe.Pointer(&gateW[0])),
		(*C.float)(unsafe.Pointer(&upW[0])),
		(*C.float)(unsafe.Pointer(&downW[0])),
	)
	return out, nil
}
