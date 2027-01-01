# OpenMini — Motor de inferență LLM local, multi-model, pentru Windows 10/11

Proiect de la zero, de la Claudiu Radu Groza (Vemeth) — https://github.com/claudiuradugroza/openmini

**OpenMini** este un motor de inferență LLM local, cu un server API OpenAI-compatibil și un CLI, pentru Windows 10 și 11 (fără Windows 7/8); o interfață desktop/TUI este o extindere planificată. Motorul rulează modele lingvistice mari pe hardware modest (8 GB RAM DDR4, 4 GB VRAM, SSD 1 TB sau mai mic), **fără a folosi llama.cpp, Ollama, Zorlo, FastGGUF, vLLM, SGLang sau orice alt motor existent** — tot stack-ul de inferență este implementat propriu.

---

## Stare actuală (ianuarie 2027)

Această secțiune descrie starea reală a codului, pe lângă planurile din secțiunile de mai sus.

### Implementat și verificat

- **Model**: Qwen3-0.6B dense, 28 de straturi, hidden 1024, 16 heads Q / 8 KV, head_dim 128, intermediate 3072, vocab 151936, embed-uri legate; ponderi BF16 în `llm/model.safetensors`, config în `llm/config.json`.
- **Motor dense**: forward prefill/decode, KV cache, atenție causală cu GQA, RoPE, RMSNorm, QK-norm, SwiGLU, sampling (temperatură, top-k, top-p, penalty de repetiție), generare și streaming; calcul F32, încărcare safetensors + tokenizer BPE.
- **Corecții recente**: adăugarea QK-norm pentru tensorii lipsa (`q_norm`/`k_norm`), corectarea layout-urilor `matmul_f32`/`swiglu_f32`, corectarea măștii de atenție și a lungimii KV, corectarea EOS-ului API (folosește `EOSId`, nu `-1`), filtrarea blocului `<think>` în streaming pe ID-urile de token speciale, mutex pentru cereri concurente, `/no_think` implicit și anularea generării la disconnect.
- **API**: `GET /v1/models`, `POST /v1/chat/completions` non-stream și SSE; implicit `127.0.0.1:8080`; răspunsuri directe fără `<think>` în mod implicit; interfață compatibilă cu API-ul OpenAI, la nivel de bază.
- **CLI**: `cmd/openmini` cu chat local, istoricul sesiunii, `/models`, `/compact`, `/memory`, `/help`, `/exit`; `build.ps1` compilează `openminid.exe` și `openmini.exe`.
- **Teste**: `pkg/engine/model_test.go` verifică prefilla pentru „What is the capital of France?” (top token 12095 „Paris”); `pkg/kernels/swiglu_test.go` verifică SwiGLU față de o referință; `go build ./...` și `go test ./...` trec.

### Verificări manuale

- API non-stream și stream pentru „What is the capital of France?” returnează `The capital of France is **Paris**.`
- Streaming nu emit `<think>` (implicit `/no_think` și filtrare pe token speciale).
- CLI cu prompt unic și interactiv (`/models`, `/exit`) funcționează; conversia multi-turn păstrează istoricul.
- `go vet` semnalizează o avertizare preexistentă în `pkg/moe/stream.go` (conversie `unsafe.Pointer` din `VirtualAlloc`); build/test trec, vet rămâne de curățat.

### Limite și lucruri planificate

- Calea validată este Qwen3-0.6B dense F32 din safetensors. MoE, quantizare Q4_0/Q4_K_M, GGUF, DeltaNet, speculative decoding, GPU, memory planner, RAG, LoRA, memorie L0–L3, language packs și provideri externi sunt planuri/scaffold-uri, nu funcționalitate validată.
- `/connect` din CLI este placeholder; providerii externi nu sunt conectați.
- `llm/model.safetensors` (~1.5 GB) nu este comitat în acest repo și este ignorat în `.gitignore`; când vrei să-l adauge, elimină acea linie (sau folosește `git add -f`) și adaugă-l prin Git LFS. `llm/tokenizer.json` (~11 MB) și celelalte fișiere mici sunt deja comitate.
- Dimensiunea vocabularului din tokenizer (151669) diferă de cea din model (151936); generarea funcționează, dar alinierea ID-urilor `151669..151935` trebuie validată dacă se folosesc token-uri speciale suplimentare.

---

## 1. Stack tehnologic

| Strat | Componentă | Limbă |
|-------|-----------|-------|
| L7 | API OpenAI-compatibil (HTTP/JSON, SSE) | Go |
| L6 | KV cache cuantizat Q8_0 + sliding window | Go |
| L5 | Executor MoE (router top-k, expert shared, cache LRU, streaming SSD) | Go |
| L4 | Executor dense (atenție, MLP, norme, RoPE) | Go |
| L3 | Kernel-uri (matmul AVX2, dequant Q4_0/Q4_K_M, rmsnorm, silu, softmax, RoPE) | C + AVX2 intrinsics |
| L2 | Tokenizer BPE (Qwen / LLaMA / Gemma, vocab + merges) | Go |
| L1 | Loader safetensors → GGUF (mmap, dtype-uri) | Go |

Comunicarea kernel-uri ↔ motor se face prin **subprocess cu JSON-lines** (izolare la crash: un crash în kernel C nu omoară motorul Go).

---

## 2. Modele țintă

Dense și MoE, tratate uniform sau specializat unde arhitectura o cere:

| Model | Arhitectură | Activ/token | Q4 aproximativ | RAM minimă |
|-------|-------------|-------------|----------------|------------|
| Qwen3.5-35B-A3B | MoE (256 exp., 8+1 activi) + Gated DeltaNet | ~3B | 12.87 GB (Q2_K) | 8–16 GB (streaming SSD) |
| Qwen3-30B-A3B | MoE (128 exp., 8 activi) | ~3B | ~17.3 GB | 4–8 GB (streaming SSD) |
| DeepSeek-V2-Lite | MoE (64 exp., 6 activi + 2 shared) | 2.4B | 5.99–8.29 GB | 6–8 GB |
| Mixtral 8×7B | MoE (8 exp., 2 activi) | ~13B | ~24.6 GB | 24 GB+ (offloading) |
| GLM-4 | Mixed (dense 9B / MoE AirX 14B activ) | ~14B | ~6 GB (9B Q4) | 6–8 GB |
| Gemma 3 | Dense (4B/12B/27B) | 4B/12B/27B | 3.15–16 GB | 4–16 GB |
| Llama 4 Scout | MoE (17B activi) | ~17B | ~10 GB (activi) | 10 GB VRAM + offloading |
| SmallThinker-21BA3B | MoE | 3B | ~8 GB (Q4_0) | 8 GB |

Motorul detectează arhitectura din `config.json` / header GGUF și aplică calea corectă: **dense** (toți parametrii activi) sau **MoE** (router + experți + shared).

---

## 3. Structura repository

```
cmd/
  openmini/       CLI/TUI cu comenzi slash (/connect, /models, /lang, /memory, /compact)
  openminid/      Daemon API OpenAI-compatibil
  kerneld/        Subproces kernel-uri (JSON-lines, izolare la crash)
pkg/
  loader/         safetensors + (planificat GGUF) loader
  tokenizer/      BPE tokenizer (Qwen / LLaMA / Gemma)
  kernels/        kernel-uri C AVX2 + wrapper cgo + tipuri JSON-lines
  quant/          dequantizare Q4_0 / Q4_K_M
  gguf/           parser GGUF (magic, versiune, KV, tensori, offseturi)
  engine/         config, model dense (forward + generate), KV cache F32
  moe/            router, experți, cache LRU, streaming SSD, executori per arhitectură
  kvcache/        KV cache Q8_0 cu sliding window
  memory/         planificator memorie (GlobalMemoryStatusEx, marjă 20%)
  sampling/       temperatură, top-k, top-p, penalizare repetiție
  api/            server HTTP OpenAI (/v1/models, /v1/chat/completions SSE)
  deltanet/       Gated DeltaNet (linear attention, Qwen3.5)
  speculative/    decodare speculative (draft Qwen3-0.6B)
  autotune/       auto-tuning expert_cache_mb la prima pornire
  gpu/            scaffold DirectCompute / Vulkan (layere dense, opțional)
```

Pachetele `moe`, `quant`, `gguf`, `kvcache`, `memory`, `deltanet`, `speculative`, `autotune` și `gpu` există în repository, dar calea validată acum este `engine` (dens F32), `api`, `tokenizer` și `loader`; celelalte sunt scaffold/planificate.

---

## 4. Etape de implementare (ordine obligatorie)

Stagii 1–3 și 7 sunt implementate/verificate pentru Qwen3-0.6B; stagii 4–6 și 8 rămân planificate/scaffold.

1. **Tokenizer + loader safetensors** — parse safetensors (header JSON + mmap) + BPE (NFC, pre-tokenizare regex, vocab + merges). Test: encodează „Hello, world!” și verifică IDs.
2. **Kernel-uri F32** — `matmul_f32` (scalar + AVX2), `rmsnorm_f32`, `rope_f32`, `attention_f32` (causal, GQA), `swiglu_f32`. Teste contra referință scalară (eroare < 1e-4).
3. **Executor dense end-to-end** — Qwen3-0.6B din safetensors, `Forward` + `Generate`, KV cache intern. Output identic cu llama.cpp la temperature=0.
4. **Quantizare Q4_0 / Q4_K_M + GGUF** — dequant block-uri, parser GGUF. Qwen3-0.6B Q4_K_M ~400 MB RAM, aceiași tokeni ca F16.
5. **Suport MoE** — router top-k + softmax renormalizat, expert shared, cache LRU global, I/O unbuffered (`FILE_FLAG_NO_BUFFERING`, aliniat 4096), prefetch predictiv. Extindere: DeepSeek-V2-Lite, Mixtral, GLM-4 AirX, Gemma 3.
6. **KV cache Q8_0 + memory planner** — blocuri 34 bytes/32 valori, sliding window, planificare RAM cu marjă 20%.
7. **Sampling + API OpenAI-compatibil** — top-k/top-p/temperature/repetition penalty, HTTP `POST /v1/chat/completions` (SSE `data: {...}\n\n` + `data: [DONE]\n\n`), `GET /v1/models`.
8. **Optimizări** — DeltaNet (30/40 layere Qwen3.5), speculative decoding (Qwen3-0.6B draft), auto-tuning (3 config `expert_cache_mb`), backend GPU opțional (DirectCompute/Vulkan, dense only).

---

## 5. Cerințe funcționale (păstrate)

Lista de mai jos reține cerințele de produs; nu toate sunt implementate încă (vezi „Stare actuală”).

- Design tip OpenCode: TUI / desktop, comenzi slash, sesiuni, integrare LSP.
- Chunking automat al cererilor cu DAG, topo-sort, rollback/reluare.
- RAG (PDF, DOCX, TXT, MD), embeddings locale (qwen3-embedding:0.6b), căutare hibridă vector + BM25/FTS5.
- LoRA / QLoRA (antrenat pe mașină separată, nu pe hardware-ul țintă).
- Proiecte cu sub-proiecte, memorie ierarhică L0→L3, SQLite disk-backed, retrieval hibrid RRF.
- Interfață multilingvă cu language packs JSON (ro.json, en.json, fr.json, ja.json), fallback engleză, validator paritate, ICU MessageFormat.
- API-uri externe: OpenRouter, Anthropic Claude, Google Gemini, DeepSeek, NVIDIA (configurabile, consent explicit, telemetrie zero by default).
- Securitate: sandbox tool-uri (whitelist shell, confirmare scrieri afară proiect), delimitare context RAG pentru prompt injection.

---

## 6. Constrângeri

- Windows 10 / 11 numai (fără Windows 7/8).
- CPU-only în MVP; GPU opțional ulterior, doar layere dense.
- Fără motoare existente: totul construit de la zero.
- Format de producție: GGUF (singurul cu quantizări gata făcute pentru toate modelele).

---

## 7. Build și rulare

Necesită Windows 10/11, Go 1.27 și CGO cu clang (de regulă `C:\PROGRA~1\LLVM\bin\clang.exe`). Modelul Qwen3-0.6B se află în `llm/`; `build.ps1` compilează ambele executabile și rulează `go mod tidy`.

```powershell
.\build.ps1
```

Aceasta produce `openminid.exe` (server API) și `openmini.exe` (CLI).

Rulare server (port implicit `127.0.0.1:8080`):
```powershell
.\openminid.exe -config llm/config.json -safetensors-dir llm -vocab llm/vocab.json -merges llm/merges.txt
```
Sau fără build prealabil:
```bash
go run ./cmd/openminid -config llm/config.json -safetensors-dir llm -vocab llm/vocab.json -merges llm/merges.txt
```

CLI (se conectează la `http://127.0.0.1:8080`):
```powershell
.\openmini.exe
```
Pentru un mesaj unic:
```powershell
.\openmini.exe "What is the capital of France?"
```
Comenzi CLI: `/models`, `/compact`, `/memory`, `/help`, `/exit`; `/connect` este un placeholder în această versiune.

Exemplu API (non-stream și stream):
```bash
curl -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"openmini","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":128,"temperature":0}'

curl -N http://127.0.0.1:8080/v1/chat/completions -X POST -H "Content-Type: application/json" \
  -d '{"model":"openmini","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":128,"temperature":0,"stream":true}'
```

Teste:
```bash
go build ./...
go test ./...
```
Testele engine necesită fișierele din `llm/`; testul engine se sare (skip) dacă lipsesc fișierele modelului.

---

## 8. Securitate

- Toate rulările LLM sunt locale; telemetria este **zero by default**.
- API-uri externe necesită consent explicit configurat în `opencode.json`.
- Sandbox pentru tool-uri: whitelist de comenzi shell + confirmare pentru scrieri în afara proiectului.
- Context RAG delimitat explicit în prompt (anti prompt injection).

---

Licență: internă / proiect OpenMini.
