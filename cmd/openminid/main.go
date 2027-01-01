package main

// cmd/openminid — daemon OpenMini: încarcă un model și expune API-ul OpenAI.

import (
	"flag"
	"log"
	"net/http"

	"openmini/pkg/api"
	"openmini/pkg/engine"
)

func main() {
	configPath := flag.String("config", "", "cale config.json")
	safetensorsDir := flag.String("safetensors-dir", "", "director cu .safetensors")
	vocabPath := flag.String("vocab", "", "cale vocab.json")
	mergesPath := flag.String("merges", "", "cale merges.txt")
	modelID := flag.String("model-id", "openmini", "ID model expus de API")
	listen := flag.String("listen", "127.0.0.1:8080", "adresa de ascultare HTTP")
	flag.Parse()

	if *configPath == "" || *safetensorsDir == "" || *vocabPath == "" || *mergesPath == "" {
		log.Fatal("folosiți: -config -safetensors-dir -vocab -merges")
	}

	model, err := engine.NewModel(*configPath, *safetensorsDir, *vocabPath, *mergesPath)
	if err != nil {
		log.Fatalf("încărcare model: %v", err)
	}
	log.Printf("model încărcat: vocab=%d", model.VocabSize())

	srv := api.NewServer(model, *modelID)
	mux := srv.Routes()

	log.Printf("OpenMini ascultă pe http://%s", *listen)
	if err := http.ListenAndServe(*listen, mux); err != nil {
		log.Fatalf("server: %v", err)
	}
}
