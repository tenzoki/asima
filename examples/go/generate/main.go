// The Go example of asirl's generation interface (plan step 53): loads the
// generative model of the directory named on the command line with the
// cache directory named second, streams a reply to one user message piece
// by piece, then prints the token count and the stop cause. It uses the Go
// package go/asirl alone.
//
//	make examples
//	build/examples/generate-go models/qwen3.5-9b build/asirl-cache "Name three rivers."
//
// A load that finds no cached file for the routed configuration builds
// one, which takes minutes and gigabytes; `make examples` runs the program
// only where the file lies in build/asirl-cache/.
package main

import (
	"fmt"
	"os"

	"asirl.local/go/asirl"
)

func main() {
	if len(os.Args) < 3 || len(os.Args) > 4 {
		fmt.Fprintf(os.Stderr, "usage: %s <model directory> <cache directory> [message]\n", os.Args[0])
		os.Exit(2)
	}
	message := "Name three rivers of Europe, one per line."
	if len(os.Args) == 4 {
		message = os.Args[3]
	}
	if err := run(os.Args[1], os.Args[2], message); err != nil {
		fmt.Fprintf(os.Stderr, "generate: %v\n", err)
		os.Exit(1)
	}
}

func run(dir, cacheDir, message string) error {
	fmt.Printf("asirl %s\n", asirl.Version())
	model, err := asirl.Load(dir, &asirl.LoadOptions{CacheDir: cacheDir})
	if err != nil {
		return fmt.Errorf("load %s: %w", dir, err)
	}
	defer model.Close()
	if model.Kind() != asirl.KindGenerate {
		return fmt.Errorf("%s is no generative model but %v", dir, model.Kind())
	}
	fmt.Printf("loaded in %.3f s\n", model.LoadSeconds())

	prompt := asirl.Prompt{
		Messages: []asirl.Message{
			{Role: "system", Content: "You are a concise assistant."},
			{Role: "user", Content: message},
		},
		// Thinking off: a variable the 9B's template reads and the 14B's ignores.
		Variables: map[string]any{"enable_thinking": false},
	}
	stream, err := model.GenerateStream(prompt, &asirl.GenerateOptions{MaxTokens: 64})
	if err != nil {
		return err
	}
	defer stream.Close()
	fmt.Printf("prompt of %d tokens:\n", stream.PromptTokens())
	for {
		piece, done, err := stream.Next()
		if err != nil {
			return err
		}
		if done {
			break
		}
		fmt.Print(piece)
	}
	fmt.Printf("\n%d tokens, stopped by %v\n", stream.TokenCount(), stream.StopCause())
	return nil
}
