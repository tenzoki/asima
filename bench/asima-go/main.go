// asima-runner runs one model through asima's Go package, for the
// measurement harness (plan step 31, "asima as a project of the harness").
// It uses the package go/asima and nothing else of the runtime, so that
// asima is timed through its published interface as every comparison
// project is timed through its own.
//
// The harness adapter bench/harness/adapters/asima.py starts this program as
// its child, one process per model, with the model loaded once, and drives
// it over standard input and output with one JSON object per line, the wire
// shape of bench/ort-go (its header is the pattern; the ops and replies are
// the same):
//
//	{"op": "load"}                       -> {"ok": true, "seconds": s}
//	{"op": "info"}                       -> {"ok": true, "version": "<asima.Version()>", "settings": {...}, "details": {...}}
//	{"op": "run", "requests": [...]}     -> {"ok": true, "seconds": s, "outcomes": [{"id": ...}, ...]}
//	{"op": "single", "requests": [...]}  -> {"ok": true, "seconds": [s, ...]}
//	{"op": "results", "requests": [...]} -> {"ok": true, "results": [...]}
//	{"op": "exit"}                       -> the process ends
//
// A request is {"id", "role", "texts"} for an embedder; the label kinds
// follow in step 37 and generation in step 53. "run" issues every request
// as one call of asima.Model.Embed over all its texts, one request after
// another, and times the loop in this process from the first request to the
// last result, so the harness charges the project for no hop. "single"
// times the first text of each request as one call. "results" returns one
// entry per text in the layout of bench/harness/raw.py: request, index,
// state ("ok", or "shortened" with a note where asima shortened the text to
// the limit), tokens, and the vector at the model's full output dimension.
// A failure of one call reports {"ok": false, "error": "..."} for the whole
// operation; a failure to read or write the pipe ends the process with a
// message on standard error.
//
// Flags name every setting; the adapter takes them from the manifest and
// passes them explicitly, so this program holds no model table of its own:
// the model directory, the token limit a text is held to (ax-k2-1's cap
// where it has one, else the model's limit, as the reference shortened),
// the dimension the model must yield, and the prefix per role.
package main

import (
	"bufio"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"runtime"
	"time"

	"asima.local/go/asima"
)

const kindEmbed = "embed"

const (
	stateOK        = "ok"
	stateShortened = "shortened"
)

type options struct {
	model         string
	kind          string
	limit         int
	dimension     int
	queryPrefix   string
	passagePrefix string
}

func parseOptions() (options, error) {
	var o options
	flag.StringVar(&o.model, "model", "", "the model directory, as the publisher ships it")
	flag.StringVar(&o.kind, "kind", "", "embed")
	flag.IntVar(&o.limit, "limit", 0, "embed: the token limit a text is shortened to, special tokens included")
	flag.IntVar(&o.dimension, "dimension", 0, "embed: the dimension the model must yield")
	flag.StringVar(&o.queryPrefix, "query-prefix", "", "embed: the prefix of a query text")
	flag.StringVar(&o.passagePrefix, "passage-prefix", "", "embed: the prefix of a passage text")
	flag.Parse()
	if o.model == "" {
		return o, errors.New("--model is required")
	}
	switch o.kind {
	case kindEmbed:
		if o.limit <= 0 || o.dimension <= 0 {
			return o, errors.New("--limit and --dimension must be positive")
		}
	default:
		return o, fmt.Errorf("--kind %q is not embed", o.kind)
	}
	return o, nil
}

// request is one line of a request set as the adapter forwards it.
type request struct {
	ID    string   `json:"id"`
	Role  string   `json:"role,omitempty"`
	Texts []string `json:"texts,omitempty"`
}

type command struct {
	Op       string    `json:"op"`
	Requests []request `json:"requests,omitempty"`
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "asima-runner: %v\n", err)
		os.Exit(1)
	}
}

func run() error {
	o, err := parseOptions()
	if err != nil {
		return err
	}

	var model *embedder
	reader := bufio.NewReader(os.Stdin)
	writer := bufio.NewWriter(os.Stdout)
	encoder := json.NewEncoder(writer)
	encoder.SetEscapeHTML(false)
	reply := func(value any) error {
		if err := encoder.Encode(value); err != nil {
			return err
		}
		return writer.Flush()
	}
	fail := func(err error) error {
		return reply(map[string]any{"ok": false, "error": err.Error()})
	}

	for {
		line, err := reader.ReadBytes('\n')
		if err != nil && !(err == io.EOF && len(line) > 0) {
			if err == io.EOF {
				return nil
			}
			return fmt.Errorf("reading a command: %w", err)
		}
		var cmd command
		if err := json.Unmarshal(line, &cmd); err != nil {
			return fmt.Errorf("a command line is not a JSON object: %w", err)
		}
		switch cmd.Op {
		case "load":
			if model != nil {
				if err := fail(errors.New("the model is already loaded")); err != nil {
					return err
				}
				continue
			}
			started := time.Now()
			loaded, err := newEmbedder(o)
			if err != nil {
				if err := fail(err); err != nil {
					return err
				}
				continue
			}
			model = loaded
			if err := reply(map[string]any{"ok": true, "seconds": time.Since(started).Seconds()}); err != nil {
				return err
			}
		case "info":
			if model == nil {
				if err := fail(errors.New("info before load")); err != nil {
					return err
				}
				continue
			}
			if err := reply(map[string]any{"ok": true, "version": asima.Version(), "settings": model.settings(), "details": details(o)}); err != nil {
				return err
			}
		case "run", "single", "results":
			if model == nil {
				if err := fail(fmt.Errorf("%s before load", cmd.Op)); err != nil {
					return err
				}
				continue
			}
			value, err := serve(model, cmd)
			if err != nil {
				if err := fail(err); err != nil {
					return err
				}
				continue
			}
			if err := reply(value); err != nil {
				return err
			}
		case "exit":
			if model != nil {
				model.close()
			}
			return nil
		default:
			if err := fail(fmt.Errorf("unknown op %q", cmd.Op)); err != nil {
				return err
			}
		}
	}
}

// serve carries out run, single and results over the requests.
func serve(model *embedder, cmd command) (any, error) {
	switch cmd.Op {
	case "run":
		started := time.Now()
		outcomes := make([]map[string]string, 0, len(cmd.Requests))
		for _, r := range cmd.Requests {
			if _, err := model.embed(r, r.Texts); err != nil {
				return nil, fmt.Errorf("request %s: %w", r.ID, err)
			}
			outcomes = append(outcomes, map[string]string{"id": r.ID})
		}
		return map[string]any{"ok": true, "seconds": time.Since(started).Seconds(), "outcomes": outcomes}, nil
	case "single":
		seconds := make([]float64, 0, len(cmd.Requests))
		for _, r := range cmd.Requests {
			if len(r.Texts) == 0 {
				return nil, fmt.Errorf("request %s has no text", r.ID)
			}
			started := time.Now()
			if _, err := model.embed(r, r.Texts[:1]); err != nil {
				return nil, fmt.Errorf("request %s: %w", r.ID, err)
			}
			seconds = append(seconds, time.Since(started).Seconds())
		}
		return map[string]any{"ok": true, "seconds": seconds}, nil
	case "results":
		results := make([]map[string]any, 0, len(cmd.Requests))
		for _, r := range cmd.Requests {
			result, err := model.embed(r, r.Texts)
			if err != nil {
				return nil, fmt.Errorf("request %s: %w", r.ID, err)
			}
			for index, embedding := range result.Embeddings {
				entry := map[string]any{"request": r.ID, "index": index, "state": stateOK, "tokens": embedding.Tokens, "vector": embedding.Vector}
				if embedding.Shortened {
					entry["state"] = stateShortened
					entry["note"] = fmt.Sprintf("over the limit of %d; asima shortened the text to its first %d tokens, special tokens kept", model.o.limit, model.o.limit)
				}
				results = append(results, entry)
			}
		}
		return map[string]any{"ok": true, "results": results}, nil
	}
	return nil, fmt.Errorf("unknown op %q", cmd.Op)
}

// embedder is the one model group of this step: the model, loaded once,
// and the options every call takes.
type embedder struct {
	o     options
	model *asima.Model
}

func newEmbedder(o options) (*embedder, error) {
	model, err := asima.Load(o.model, nil)
	if err != nil {
		return nil, fmt.Errorf("load %s: %w", o.model, err)
	}
	if model.Dimension() != o.dimension {
		model.Close()
		return nil, fmt.Errorf("%s yields %d dimensions, the manifest records %d", o.model, model.Dimension(), o.dimension)
	}
	return &embedder{o: o, model: model}, nil
}

func (e *embedder) prefix(role string) (string, error) {
	switch role {
	case "query":
		return e.o.queryPrefix, nil
	case "passage":
		return e.o.passagePrefix, nil
	}
	return "", fmt.Errorf("role %q is neither query nor passage", role)
}

// embed is one call over texts under the role's prefix and the limit.
func (e *embedder) embed(r request, texts []string) (*asima.EmbedResult, error) {
	prefix, err := e.prefix(r.Role)
	if err != nil {
		return nil, err
	}
	return e.model.Embed(texts, &asima.EmbedOptions{Prefix: prefix, TokenLimit: e.o.limit})
}

func (e *embedder) settings() map[string]any {
	return map[string]any{
		"kind":           kindEmbed,
		"interface":      "the Go package go/asima over the C interface runtime/include/asima.h, one Embed call per request",
		"device":         "the default Metal device",
		"batching":       "the texts of a request tokenised in parallel, sorted by length and packed into batches of 16 sequences, one command buffer each (runtime/src/pipeline)",
		"pooling":        "as the model's sentence-transformers modules prescribe",
		"normalise":      "unit length where a Normalize module follows the pooling",
		"dimension":      e.o.dimension,
		"limit":          e.o.limit,
		"over_limit":     "shortened to the first limit tokens, special tokens kept",
		"query_prefix":   e.o.queryPrefix,
		"passage_prefix": e.o.passagePrefix,
		"tokenizer":      "the model's tokenizer.json, read by the runtime",
		"memory_limit":   "the machine's own figure",
		"build":          asima.Build(),
	}
}

func (e *embedder) close() {
	_ = e.model.Close()
}

// details names the program and the build for the record.
func details(o options) map[string]any {
	return map[string]any{
		"program":    "bench/asima-go",
		"go_version": runtime.Version(),
		"version":    asima.Version(),
		"build":      asima.Build(),
		"model_dir":  o.model,
	}
}
