// The Go example of the label calls (plan step 42): loads the model of the
// directory named on the command line, asks which call it answers, and
// either labels every token of one text (a token classifier such as
// sat-3l-sm or the named-entity model) or labels one pair of texts (a
// sequence classifier such as the zero-shot classifier). It uses the Go
// package go/asirl alone, which wraps the published C interface. A text
// over the token limit is refused here (RefuseOverLimit), to show the
// caller's choice; without the flag it would be shortened and Shortened
// would say so.
//
//	make examples
//	build/examples/labels-go models/sat-3l-sm "Ein Satz. Und noch einer."
//	build/examples/labels-go models/bge-m3-zeroshot-v2.0-c "The Commission shall adopt implementing acts." "This sentence imposes an obligation."
package main

import (
	"fmt"
	"os"

	"asirl.local/go/asirl"
)

func main() {
	if len(os.Args) < 2 || len(os.Args) > 4 {
		fmt.Fprintf(os.Stderr, "usage: %s <model directory> [text | premise hypothesis]\n", os.Args[0])
		os.Exit(2)
	}
	if err := run(os.Args[1], os.Args[2:]); err != nil {
		fmt.Fprintf(os.Stderr, "labels: %v\n", err)
		os.Exit(1)
	}
}

func run(dir string, arguments []string) error {
	fmt.Printf("asirl %s\n", asirl.Version())
	model, err := asirl.Load(dir, nil)
	if err != nil {
		return fmt.Errorf("load %s: %w", dir, err)
	}
	defer model.Close()
	fmt.Printf("loaded in %.3f s: kind %v, token limit %d\n", model.LoadSeconds(), model.Kind(), model.TokenLimit())

	options := &asirl.LabelOptions{RefuseOverLimit: true}
	switch model.Kind() {
	case asirl.KindLabelTokens:
		text := "Das ist ein Satz. Und noch einer, der weitergeht."
		if len(arguments) >= 1 {
			text = arguments[0]
		}
		result, err := model.LabelTokens([]string{text}, options)
		if err != nil {
			return err
		}
		labelled := result.Texts[0]
		fmt.Printf("%d tokens, %d label names\n", len(labelled.IDs), len(result.Names))
		for i, id := range labelled.IDs {
			fmt.Printf("  %6d  %-12s %.3f\n", id, result.Names[labelled.Labels[i]], labelled.Scores[i])
		}
	case asirl.KindLabelPairs:
		pair := asirl.Pair{First: "The Commission shall adopt implementing acts.", Second: "This sentence imposes an obligation."}
		if len(arguments) >= 1 {
			pair.First = arguments[0]
		}
		if len(arguments) == 2 {
			pair.Second = arguments[1]
		}
		result, err := model.LabelPairs([]asirl.Pair{pair}, options)
		if err != nil {
			return err
		}
		labelled := result.Pairs[0]
		fmt.Printf("%d tokens, label %s\n", labelled.Tokens, result.Names[labelled.Label])
		for i, probability := range labelled.Probabilities {
			fmt.Printf("  %-16s %.4f\n", result.Names[i], probability)
		}
	default:
		return fmt.Errorf("%s answers Embed, not a label call; examples/go/embed shows that", dir)
	}
	return nil
}
