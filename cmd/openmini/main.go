package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"
)

type chatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type chatRequest struct {
	Model       string        `json:"model"`
	Messages    []chatMessage `json:"messages"`
	MaxTokens   int           `json:"max_tokens"`
	Temperature *float64      `json:"temperature,omitempty"`
	Stream      bool          `json:"stream"`
}

type chatResponse struct {
	Choices []struct {
		Message chatMessage `json:"message"`
	} `json:"choices"`
}

type modelsResponse struct {
	Data []struct {
		ID string `json:"id"`
	} `json:"data"`
}

type client struct {
	server  string
	model   string
	http    *http.Client
	history []chatMessage
}

func main() {
	server := flag.String("server", "http://127.0.0.1:8080", "serverul OpenMini")
	model := flag.String("model", "openmini", "modelul din server")
	flag.Parse()

	c := &client{
		server: strings.TrimRight(*server, "/"),
		model:  *model,
		http:   &http.Client{Timeout: 120 * time.Second},
	}

	args := flag.Args()
	if len(args) > 0 {
		if len(args) == 1 && strings.HasPrefix(args[0], "/") {
			if !c.slash(args[0]) {
				return
			}
			return
		}
		resp, err := c.complete(strings.Join(args, " "))
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		fmt.Println(resp)
		return
	}

	fmt.Println("OpenMini — chat local. /help pentru comenzi, /exit pentru ieșire.")
	scanner := bufio.NewScanner(os.Stdin)
	scanner.Buffer(make([]byte, 1<<20), 1<<20)
	for {
		fmt.Print("> ")
		if !scanner.Scan() {
			break
		}
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		if strings.HasPrefix(line, "/") {
			if !c.slash(line) {
				break
			}
			continue
		}
		resp, err := c.complete(line)
		if err != nil {
			fmt.Println(err)
			continue
		}
		fmt.Println(resp)
		c.history = append(c.history,
			chatMessage{Role: "user", Content: line},
			chatMessage{Role: "assistant", Content: resp},
		)
	}
	if err := scanner.Err(); err != nil {
		fmt.Fprintln(os.Stderr, err)
	}
	fmt.Println("La revedere.")
}

func (c *client) complete(prompt string) (string, error) {
	messages := append(append([]chatMessage{}, c.history...), chatMessage{Role: "user", Content: prompt})
	temperature := 0.0
	body, err := json.Marshal(chatRequest{
		Model:       c.model,
		Messages:    messages,
		MaxTokens:   512,
		Temperature: &temperature,
		Stream:      false,
	})
	if err != nil {
		return "", err
	}
	ctx, cancel := context.WithTimeout(context.Background(), 110*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.server+"/v1/chat/completions", bytes.NewReader(body))
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := c.http.Do(req)
	if err != nil {
		return "", fmt.Errorf("nu pot conecta la serverul %s: %w (derivați openminid.exe)", c.server, err)
	}
	defer resp.Body.Close()
	respBody, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", err
	}
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("server a returnat %s: %s", resp.Status, strings.TrimSpace(string(respBody)))
	}
	var chatResp chatResponse
	if err := json.Unmarshal(respBody, &chatResp); err != nil {
		return "", err
	}
	if len(chatResp.Choices) == 0 {
		return "", fmt.Errorf("serverul a returnat un răspuns gol")
	}
	return chatResp.Choices[0].Message.Content, nil
}

func (c *client) models() ([]string, error) {
	resp, err := c.http.Get(c.server + "/v1/models")
	if err != nil {
		return nil, fmt.Errorf("nu pot conecta la serverul %s: %w", c.server, err)
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("server a returnat %s: %s", resp.Status, strings.TrimSpace(string(body)))
	}
	var mr modelsResponse
	if err := json.Unmarshal(body, &mr); err != nil {
		return nil, err
	}
	ids := make([]string, 0, len(mr.Data))
	for _, m := range mr.Data {
		ids = append(ids, m.ID)
	}
	return ids, nil
}

func (c *client) slash(line string) bool {
	args := strings.Fields(line)
	cmd := strings.ToLower(args[0])
	switch cmd {
	case "/exit":
		return false
	case "/help":
		fmt.Println("/models — listăază modelele")
		fmt.Println("/compact — reduce istoricul la ultimele 12 mesaje")
		fmt.Println("/memory — afișează starea sesiunii")
		fmt.Println("/lang <ro|en|fr|ja> — afișează limba interfeței")
		fmt.Println("/exit — ieșire")
		fmt.Println("(orice alt text — chat cu serverul)")
	case "/models":
		ids, err := c.models()
		if err != nil {
			fmt.Println(err)
			return true
		}
		for _, id := range ids {
			fmt.Println(id)
		}
	case "/lang":
		if len(args) < 2 {
			fmt.Println("Limba interfeței: ro (această versiune).")
			return true
		}
		fmt.Println("Limba schimbată la", args[1])
	case "/memory":
		pairs := len(c.history) / 2
		fmt.Printf("Sesiune: %d tușe de conversație, %d mesaje.\n", pairs, len(c.history))
	case "/compact":
		if len(c.history) > 12 {
			c.history = append([]chatMessage{}, c.history[len(c.history)-12:]...)
			fmt.Println("Istoricul a fost comprimat (păstrați ultimele 12 mesaje).")
		} else {
			fmt.Println("Istoricul este deja scurt; nimic de comprimat.")
		}
	case "/connect":
		if len(args) < 2 {
			fmt.Println("Usage: /connect <openrouter|anthropic|gemini|deepseek|nvidia>")
			return true
		}
		fmt.Printf("Providerul %s nu este configurat; chatul local folosește serverul %s.\n", args[1], c.server)
	default:
		fmt.Println("Comandă necunoscută. Tastați /help.")
	}
	return true
}
