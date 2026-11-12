// The Go example of the asima interface (plan step 31): loads the model of
// the directory named on the command line, embeds one text and prints the
// dimension and the first values of the vector. It uses the Go package
// go/asima alone, which wraps the published C interface.
//
//	make examples
//	build/examples/embed-go models/all-MiniLM-L6-v2 "A sentence to embed."
package main

import (
	"fmt"
	"os"
	"strings"

	"asima.local/go/asima"
)

func main() {
	if len(os.Args) < 2 || len(os.Args) > 3 {
		fmt.Fprintf(os.Stderr, "usage: %s <model directory> [text]\n", os.Args[0])
		os.Exit(2)
	}
	text := "The quick brown fox jumps over the lazy dog."
	if len(os.Args) == 3 {
		text = os.Args[2]
	}
	if err := run(os.Args[1], text); err != nil {
		fmt.Fprintf(os.Stderr, "embed: %v\n", err)
		os.Exit(1)
	}
}

func run(dir, text string) error {
	fmt.Printf("asima %s\n", asima.Version())
	model, err := asima.Load(dir, nil)
	if err != nil {
		return fmt.Errorf("load %s: %w", dir, err)
	}
	defer model.Close()
	fmt.Printf("loaded in %.3f s: dimension %d, token limit %d\n", model.LoadSeconds(), model.Dimension(), model.TokenLimit())

	result, err := model.Embed([]string{text}, nil)
	if err != nil {
		return err
	}
	embedding := result.Embeddings[0]
	shortened := ""
	if embedding.Shortened {
		shortened = " (shortened)"
	}
	values := make([]string, 0, 8)
	for i, value := range embedding.Vector {
		if i == 8 {
			values = append(values, "...")
			break
		}
		values = append(values, fmt.Sprintf("%.6f", value))
	}
	fmt.Printf("%d tokens%s, %d dimensions: %s\n", embedding.Tokens, shortened, result.Dimension, strings.Join(values, " "))
	return nil
}
