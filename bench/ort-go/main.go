// ort-runner runs one ONNX model through ONNX Runtime as ax-k2-1 runs it, for
// the measurement harness (plan step 12, "ONNX Runtime").
//
// The harness adapter bench/harness/adapters/ort.py starts this program as its
// child, one process per model, with the model loaded once, and drives it
// over standard input and output with one JSON object per line:
//
//	{"op": "load"}                       -> {"ok": true, "seconds": s}
//	{"op": "info"}                       -> {"ok": true, "version": "1.25.0", "settings": {...}, "details": {...}}
//	{"op": "run", "requests": [...]}     -> {"ok": true, "seconds": s, "outcomes": [{"id": ...}, ...]}
//	{"op": "single", "requests": [...]}  -> {"ok": true, "seconds": [s, ...]}
//	{"op": "results", "requests": [...]} -> {"ok": true, "results": [...]}
//	{"op": "exit"}                       -> the process ends
//
// A request is {"id", "role", "texts"} for an embedder, {"id", "texts"} for a
// token-label model and {"id", "pairs": [[premise, hypothesis], ...]} for the
// classifier. "run" issues every text or pair of every request one after
// another and times the loop in this process, from the first request to the
// last result, so the harness charges the project for no hop. "single" times
// the first text or pair of each request as one call. "results" returns one
// entry per text or pair in the layout of bench/harness/raw.py: request,
// index, state, note, tokens, and by the kind the vector, the ids with their
// labels, or the label with the class probabilities. A failure of one call
// reports {"ok": false, "error": "..."} for the whole operation.
//
// The call shape per model group mirrors ax-k2-1 (analysis
// 261109-1831-request-sets-and-comparison-protocol.md, part (a) and part (d),
// "ONNX Runtime: invocation and settings"): a session from
// ort.NewDynamicAdvancedSession with nil options, so the CPU provider and the
// runtime's default threads; per text one tokenisation, int64 tensors of
// shape [1, seq], one Run, post-processing in Go. The groups are in runner.go.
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
	"runtime/debug"
	"time"

	ort "github.com/yalue/onnxruntime_go"
)

// Flags name every setting; the adapter takes them from the manifest and from
// ax-k2-1's configuration and passes them explicitly, so this program holds no
// model table of its own.
type options struct {
	library       string
	model         string
	tokenizer     string
	kind          string
	pooling       string
	dimension     int
	cap           int
	queryPrefix   string
	passagePrefix string
	window        int
	stride        int
	threshold     float64
	lastWindow    string
	special       string
	maxSeq        int
}

func parseOptions() (options, error) {
	var o options
	flag.StringVar(&o.library, "library", "", "the ONNX Runtime shared library")
	flag.StringVar(&o.model, "model", "", "the ONNX model file")
	flag.StringVar(&o.tokenizer, "tokenizer", "", "the tokenizer.json ax-k2-1 uses for the model")
	flag.StringVar(&o.kind, "kind", "", "embed | label_tokens | label_pairs")
	flag.StringVar(&o.pooling, "pooling", "", "embed: mean | cls")
	flag.IntVar(&o.dimension, "dimension", 0, "embed: the hidden width the graph must yield")
	flag.IntVar(&o.cap, "cap", 0, "embed: the token cap; a text with more real tokens is refused")
	flag.StringVar(&o.queryPrefix, "query-prefix", "", "embed: the prefix of a query text")
	flag.StringVar(&o.passagePrefix, "passage-prefix", "", "embed: the prefix of a passage text")
	flag.IntVar(&o.window, "window", 0, "label_tokens: the window in tokens, special tokens included")
	flag.IntVar(&o.stride, "stride", 0, "label_tokens: the stride between windows")
	flag.Float64Var(&o.threshold, "threshold", 0, "label_tokens with one score per token: sigmoid(score) > threshold labels 1")
	flag.StringVar(&o.lastWindow, "last-window", "", "label_tokens: full (the last window is pulled back to hold a full body, sat-3l-sm) | remainder (it holds the rest, the named-entity model)")
	flag.StringVar(&o.special, "special-positions", "", "label_tokens: keep (ids and labels carry the two special positions, as the named-entity reference does) | drop (as the sat-3l-sm reference does)")
	flag.IntVar(&o.maxSeq, "max-seq", 0, "label_pairs: the longest pair in tokens; a longer pair is refused")
	flag.Parse()
	for name, value := range map[string]string{"library": o.library, "model": o.model, "tokenizer": o.tokenizer, "kind": o.kind} {
		if value == "" {
			return o, fmt.Errorf("--%s is required", name)
		}
	}
	switch o.kind {
	case kindEmbed:
		if o.pooling != "mean" && o.pooling != "cls" {
			return o, errors.New("--pooling must be mean or cls")
		}
		if o.dimension <= 0 || o.cap <= 0 {
			return o, errors.New("--dimension and --cap must be positive")
		}
	case kindLabelTokens:
		if o.window <= 2 || o.stride <= 0 || o.stride > o.window-2 {
			return o, errors.New("--window must exceed 2 and --stride must lie in [1, window-2]")
		}
		if o.lastWindow != "full" && o.lastWindow != "remainder" {
			return o, errors.New("--last-window must be full or remainder")
		}
		if o.special != "keep" && o.special != "drop" {
			return o, errors.New("--special-positions must be keep or drop")
		}
	case kindLabelPairs:
		if o.maxSeq <= 3 {
			return o, errors.New("--max-seq must exceed the three special tokens of a pair")
		}
	default:
		return o, fmt.Errorf("--kind %q is not embed, label_tokens or label_pairs", o.kind)
	}
	return o, nil
}

// request is one line of a request set as the adapter forwards it.
type request struct {
	ID    string      `json:"id"`
	Role  string      `json:"role,omitempty"`
	Texts []string    `json:"texts,omitempty"`
	Pairs [][2]string `json:"pairs,omitempty"`
}

type command struct {
	Op       string    `json:"op"`
	Requests []request `json:"requests,omitempty"`
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "ort-runner: %v\n", err)
		os.Exit(1)
	}
}

func run() error {
	o, err := parseOptions()
	if err != nil {
		return err
	}
	ort.SetSharedLibraryPath(o.library)
	if err := ort.InitializeEnvironment(); err != nil {
		return fmt.Errorf("InitializeEnvironment with %s: %w", o.library, err)
	}
	defer func() { _ = ort.DestroyEnvironment() }()

	var model runner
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
			loaded, err := newRunner(o)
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
			if err := reply(map[string]any{"ok": true, "version": ort.GetVersion(), "settings": model.settings(), "details": details(o)}); err != nil {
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
func serve(model runner, cmd command) (any, error) {
	switch cmd.Op {
	case "run":
		started := time.Now()
		outcomes := make([]map[string]string, 0, len(cmd.Requests))
		for _, r := range cmd.Requests {
			if err := model.each(r, func(index int) error { return model.compute(r, index) }); err != nil {
				return nil, fmt.Errorf("request %s: %w", r.ID, err)
			}
			outcomes = append(outcomes, map[string]string{"id": r.ID})
		}
		return map[string]any{"ok": true, "seconds": time.Since(started).Seconds(), "outcomes": outcomes}, nil
	case "single":
		seconds := make([]float64, 0, len(cmd.Requests))
		for _, r := range cmd.Requests {
			started := time.Now()
			if err := model.compute(r, 0); err != nil {
				return nil, fmt.Errorf("request %s: %w", r.ID, err)
			}
			seconds = append(seconds, time.Since(started).Seconds())
		}
		return map[string]any{"ok": true, "seconds": seconds}, nil
	case "results":
		results := make([]map[string]any, 0, len(cmd.Requests))
		for _, r := range cmd.Requests {
			err := model.each(r, func(index int) error {
				entry, err := model.result(r, index)
				if err != nil {
					return err
				}
				results = append(results, entry)
				return nil
			})
			if err != nil {
				return nil, fmt.Errorf("request %s: %w", r.ID, err)
			}
		}
		return map[string]any{"ok": true, "results": results}, nil
	}
	return nil, fmt.Errorf("unknown op %q", cmd.Op)
}

// details names the program and its modules for the record.
func details(o options) map[string]any {
	modules := map[string]string{}
	if info, ok := debug.ReadBuildInfo(); ok {
		for _, dep := range info.Deps {
			modules[dep.Path] = dep.Version
		}
	}
	return map[string]any{
		"program":    "bench/ort-go",
		"go_version": runtime.Version(),
		"modules":    modules,
		"library":    o.library,
		"model_file": o.model,
		"tokenizer":  o.tokenizer,
	}
}
