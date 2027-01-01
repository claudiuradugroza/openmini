// cmd/kerneld — subprocessul de kernel-uri (izolare la crash).
// Ascultă cereri JSON-lines pe stdin și scrie răspunsuri JSON-lines pe stdout.
// Fiecare kernel rulează aici; un crash în C nu omoară motorul principal Go.

package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"log"
	"os"

	"openmini/pkg/kernels"
)

type request struct {
	ID   string                 `json:"id"`
	Op   string                 `json:"op"`
	Args map[string]interface{} `json:"args"`
}

type response struct {
	ID     string                 `json:"id"`
	Ok     bool                   `json:"ok"`
	Result map[string]interface{} `json:"result,omitempty"`
	Error  string                 `json:"error,omitempty"`
}

func toFloats(v interface{}) ([]float32, error) {
	arr, ok := v.([]interface{})
	if !ok {
		return nil, fmt.Errorf("valoare ne-așteptată (lista așteptată)")
	}
	out := make([]float32, len(arr))
	for i, x := range arr {
		f, err := toFloat(x)
		if err != nil {
			return nil, fmt.Errorf("element %d: %w", i, err)
		}
		out[i] = float32(f)
	}
	return out, nil
}

func toFloats32(v interface{}) ([]float32, error) {
	arr, ok := v.([]interface{})
	if !ok {
		return nil, fmt.Errorf("valoare ne-așteptată (lista așteptată)")
	}
	out := make([]float32, len(arr))
	for i, x := range arr {
		switch xx := x.(type) {
		case float64:
			out[i] = float32(xx)
		case float32:
			out[i] = xx
		case json.Number:
			f, err := xx.Float64()
			if err != nil {
				return nil, err
			}
			out[i] = float32(f)
		default:
			return nil, fmt.Errorf("element %d tip neașteptat %T", i, x)
		}
	}
	return out, nil
}

func toFloat(x interface{}) (float64, error) {
	switch xx := x.(type) {
	case float64:
		return xx, nil
	case json.Number:
		return xx.Float64()
	default:
		return 0, fmt.Errorf("tip neașteptat %T", x)
	}
}

func toInts(v interface{}) ([]int, error) {
	arr, ok := v.([]interface{})
	if !ok {
		return nil, fmt.Errorf("lista de int așteptată")
	}
	out := make([]int, len(arr))
	for i, x := range arr {
		f, err := toFloat(x)
		if err != nil {
			return nil, err
		}
		out[i] = int(f)
	}
	return out, nil
}

func toInt(v interface{}) (int, error) {
	f, err := toFloat(v)
	if err != nil {
		return 0, err
	}
	return int(f), nil
}

func dispatch(req *request) *response {
	resp := &response{ID: req.ID}
	switch req.Op {
	case "matmul":
		a, err := toFloats32(req.Args["a"])
		if err != nil {
			resp.Error = err.Error()
			return resp
		}
		b, err := toFloats32(req.Args["b"])
		if err != nil {
			resp.Error = err.Error()
			return resp
		}
		M, err := toInt(req.Args["M"])
		if err != nil {
			resp.Error = err.Error()
			return resp
		}
		K, err := toInt(req.Args["K"])
		if err != nil {
			resp.Error = err.Error()
			return resp
		}
		N, err := toInt(req.Args["N"])
		if err != nil {
			resp.Error = err.Error()
			return resp
		}
		c, err := kernels.MatMul(a, b, M, K, N)
		if err != nil {
			resp.Error = err.Error()
			return resp
		}
		resp.Ok = true
		resp.Result = map[string]interface{}{"c": c}
	case "rmsnorm":
		x, err := toFloats32(req.Args["x"])
		if err != nil {
			resp.Error = err.Error()
			return resp
		}
		w, err := toFloats32(req.Args["weight"])
		if err != nil {
			resp.Error = err.Error()
			return resp
		}
		eps, err := toFloat(req.Args["eps"])
		if err != nil {
			resp.Error = err.Error()
			return resp
		}
		out, err := kernels.RMSNorm(x, w, float32(eps))
		if err != nil {
			resp.Error = err.Error()
			return resp
		}
		resp.Ok = true
		resp.Result = map[string]interface{}{"out": out}
	case "silu":
		x, err := toFloats32(req.Args["x"])
		if err != nil {
			resp.Error = err.Error()
			return resp
		}
		out := kernels.Silu(x)
		resp.Ok = true
		resp.Result = map[string]interface{}{"out": out}
	case "rope":
		q, err := toFloats32(req.Args["q"])
		if err != nil {
			resp.Error = err.Error()
			return resp
		}
		k, err := toFloats32(req.Args["k"])
		if err != nil {
			resp.Error = err.Error()
			return resp
		}
		n, err := toInt(req.Args["n"])
		if err != nil {
			resp.Error = err.Error()
			return resp
		}
		headDim, err := toInt(req.Args["head_dim"])
		if err != nil {
			resp.Error = err.Error()
			return resp
		}
		base, err := toInt(req.Args["base"])
		if err != nil {
			resp.Error = err.Error()
			return resp
		}
		pos, err := toInt(req.Args["pos"])
		if err != nil {
			resp.Error = err.Error()
			return resp
		}
		if err := kernels.RoPE(q, k, n, headDim, base, pos); err != nil {
			resp.Error = err.Error()
			return resp
		}
		resp.Ok = true
		resp.Result = map[string]interface{}{"q": q, "k": k}
	case "attention":
		q, err := toFloats32(req.Args["q"])
		if err != nil {
			resp.Error = err.Error()
			return resp
		}
		k, err := toFloats32(req.Args["k"])
		if err != nil {
			resp.Error = err.Error()
			return resp
		}
		v, err := toFloats32(req.Args["v"])
		if err != nil {
			resp.Error = err.Error()
			return resp
		}
		nQ, err := toInt(req.Args["n_q"])
		if err != nil {
			resp.Error = err.Error()
			return resp
		}
		nKV, err := toInt(req.Args["n_kv"])
		if err != nil {
			resp.Error = err.Error()
			return resp
		}
		headDim, err := toInt(req.Args["head_dim"])
		if err != nil {
			resp.Error = err.Error()
			return resp
		}
		nKVHeads, err := toInt(req.Args["n_kv_heads"])
		if err != nil {
			resp.Error = err.Error()
			return resp
		}
		scale, err := toFloat(req.Args["scale"])
		if err != nil {
			resp.Error = err.Error()
			return resp
		}
		var mask []int32
		if mv, ok := req.Args["mask"]; ok {
			maskInts, err := toInts(mv)
			if err != nil {
				resp.Error = err.Error()
				return resp
			}
			mask = make([]int32, len(maskInts))
			for i, v := range maskInts {
				mask[i] = int32(v)
			}
		}
		out, err := kernels.Attention(q, k, v, nQ, nKV, headDim, nKVHeads, mask, float32(scale))
		if err != nil {
			resp.Error = err.Error()
			return resp
		}
		resp.Ok = true
		resp.Result = map[string]interface{}{"out": out}
	case "swiglu":
		x, err := toFloats32(req.Args["x"])
		if err != nil {
			resp.Error = err.Error()
			return resp
		}
		inDim, err := toInt(req.Args["in_dim"])
		if err != nil {
			resp.Error = err.Error()
			return resp
		}
		hiddenDim, err := toInt(req.Args["hidden_dim"])
		if err != nil {
			resp.Error = err.Error()
			return resp
		}
		gateW, err := toFloats32(req.Args["gate_w"])
		if err != nil {
			resp.Error = err.Error()
			return resp
		}
		upW, err := toFloats32(req.Args["up_w"])
		if err != nil {
			resp.Error = err.Error()
			return resp
		}
		downW, err := toFloats32(req.Args["down_w"])
		if err != nil {
			resp.Error = err.Error()
			return resp
		}
		out, err := kernels.SwiGLU(x, inDim, hiddenDim, gateW, upW, downW)
		if err != nil {
			resp.Error = err.Error()
			return resp
		}
		resp.Ok = true
		resp.Result = map[string]interface{}{"out": out}
	default:
		resp.Error = fmt.Errorf("op necunoscut: %s", req.Op).Error()
		return resp
	}
	return resp
}

func main() {
	log.SetFlags(0)
	scanner := bufio.NewScanner(os.Stdin)
	scanner.Buffer(make([]byte, 1<<22), 1<<26) // până la ~64 MB per linie
	writer := bufio.NewWriter(os.Stdout)
	enc := json.NewEncoder(writer)
	for scanner.Scan() {
		line := scanner.Bytes()
		if len(line) == 0 {
			continue
		}
		var req request
		if err := json.Unmarshal(line, &req); err != nil {
			resp := &response{Error: fmt.Errorf("parse request: %w", err).Error()}
			enc.Encode(resp)
			writer.Flush()
			continue
		}
		resp := dispatch(&req)
		if err := enc.Encode(resp); err != nil {
			log.Printf("encode response: %v", err)
		}
		writer.Flush()
	}
	if err := scanner.Err(); err != nil {
		log.Fatalf("scanner: %v", err)
	}
}
