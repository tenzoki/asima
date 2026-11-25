// asirl-runner runs one model through asirl's Go package, for the
// measurement harness (plan step 31, "asirl as a project of the harness";
// the label kinds from step 37, generation from step 53). It uses the package go/asirl and nothing
// else of the runtime, so that asirl is timed through its published
// interface as every comparison project is timed through its own.
//
// The harness adapter bench/harness/adapters/asirl.py starts this program as
// its child, one process per model, with the model loaded once, and drives
// it over standard input and output with one JSON object per line, the wire
// shape of bench/ort-go (its header is the pattern; the ops and replies are
// the same):
//
//	{"op": "load"}                       -> {"ok": true, "seconds": s}
//	{"op": "info"}                       -> {"ok": true, "version": "<asirl.Version()>", "chip_class": "m2"|"m3", "settings": {...}, "details": {..., "cache": {"dir", "state", "build_seconds"}}}
//	{"op": "run", "requests": [...]}     -> {"ok": true, "seconds": s, "outcomes": [{"id": ...}, ...]}
//	{"op": "single", "requests": [...]}  -> {"ok": true, "seconds": [s, ...]}
//	{"op": "results", "requests": [...]} -> {"ok": true, "results": [...]}
//	{"op": "first_piece", "requests": [...]} -> {"ok": true, "seconds": [s, ...]}        (generate)
//	{"op": "scores", "sequences": [[id, ...], ...]} -> {"ok": true, "tokens": [[id, ...], ...]} (generate)
//	{"op": "exit"}                       -> the process ends
//
// A request is {"id", "role", "texts"} for an embedder, {"id", "texts"} for
// a token-label model, {"id", "pairs"} for the classifier and {"id",
// "messages": [{"role", "content"}, ...], "template_vars": {...},
// "max_tokens", "temperature"} for a generative model, the shape of
// bench/llamacpp's runner. For a generative model "run" generates each
// request through Generate, one after another, with the option to continue
// past the end token set, so that every request generates exactly
// max_tokens tokens (the report's token rule, part (c)); each outcome
// carries the prompt's tokens, the generated tokens and the stop cause as
// the package reports them, which the harness holds to the rule.
// "first_piece" streams each request through GenerateStream until the
// first non-empty piece and reports the seconds from the start of the
// request to it. "scores" returns for each sequence of token ids the most
// likely next token after each of its positions (Score), which the adapter
// serves most_likely_tokens with. The chat template, the tokenizer, the
// loop and the sampler are the runtime's own, for every backend. For the
// encoder kinds "run" issues every request as one call of the
// model's method over all its texts or pairs, one request after another,
// and times the loop in this process from the first request to the last
// result, so the harness charges the project for no hop. "single" times
// the first text or the first pair of each request as one call. "results"
// returns one entry per text or pair in the layout of bench/harness/raw.py:
// request, index, state ("ok", or "shortened" with a note where asirl
// shortened the text or pair to the limit), tokens, and by the kind the
// vector at the model's full output dimension, the token ids with one
// label per token, or the pair label with the class probabilities. A
// failure of one call reports {"ok": false, "error": "..."} for the whole
// operation; a failure to read or write the pipe ends the process with a
// message on standard error.
//
// Flags name every setting; the adapter takes them from the manifest and
// from ax-k2-1's configuration and passes them explicitly, so this program
// holds no model table of its own: the model directory, the token limit a
// text is held to (the limit the run names, bench/harness/adapters/base.py
// token_limit: the reference's in a closeness run, ax-k2-1's cap where it
// has one else the model's limit in a timed run), for an embedder the
// dimension the model must
// yield and the prefix per role, and for a token-label model the window
// settings of ax-k2-1 (bench/harness/adapters/ort.py, TOKEN_LABEL_SETTINGS:
// the stride, the geometry of the last window, whether the special
// positions are kept, and the threshold of a head with one score).
//
// The backend and the weights (layer plan step 14). --backend names the
// backend the load takes (own, mlx or llamacpp), passed to the package as
// the load option Backend; empty leaves the load to the router. --weights
// names the weights (f16), passed as the option Weights; empty takes the
// routed ones. The adapter names both from the configuration it runs,
// <backend>-<weights>, so the configuration and not the environment picks
// the backend. The info reply's details.backend names what the library
// reports it took (asirl.Model.Backend, Weights), not what was asked.
//
// The kernel variants (plan step 32, 261116-2028). --kernel-variants names
// the variants of the own path, "m2" or "apple9:<kernel>,<kernel>", passed
// as the load option KernelVariants; empty takes the routing entry's. The
// adapter passes it on every own configuration: own-f16 is "m2",
// own-f16-a9.<k>.<k> is "apple9:<k>,<k>". The info reply's
// details.backend.kernel_variants is what the library reports the forward
// dispatches (asirl.Model.KernelVariants), "" off the own path.
//
// "asirl-runner --chip-class" prints the device's chip class (m2 or m3,
// asirl.DeviceChipClass) on one line and exits, loading no model: the
// adapter reads the routing entry of that class before it names a
// configuration.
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

	"asirl.local/go/asirl"
)

const (
	kindEmbed       = "embed"
	kindLabelTokens = "label_tokens"
	kindLabelPairs  = "label_pairs"
	kindGenerate    = "generate"
)

const (
	stateOK        = "ok"
	stateShortened = "shortened"
)

type options struct {
	model          string
	kind           string
	limit          int
	dimension      int
	queryPrefix    string
	passagePrefix  string
	stride         int
	lastWindow     string
	special        string
	threshold      float64
	cacheDir       string
	backend        string
	weights        string
	kernelVariants string
}

func parseOptions() (options, error) {
	var o options
	flag.StringVar(&o.model, "model", "", "the model directory, as the publisher ships it")
	flag.StringVar(&o.kind, "kind", "", "embed | label_tokens | label_pairs | generate")
	flag.IntVar(&o.limit, "limit", 0, "the token limit a text or pair is held to, special tokens included; label_tokens: the window")
	flag.IntVar(&o.dimension, "dimension", 0, "embed: the dimension the model must yield")
	flag.StringVar(&o.queryPrefix, "query-prefix", "", "embed: the prefix of a query text")
	flag.StringVar(&o.passagePrefix, "passage-prefix", "", "embed: the prefix of a passage text")
	flag.IntVar(&o.stride, "stride", 0, "label_tokens: the stride between windows over a text longer than the window")
	flag.StringVar(&o.lastWindow, "last-window", "", "label_tokens: full (the last window is pulled back to hold a full body) | remainder (it holds the rest)")
	flag.StringVar(&o.special, "special-positions", "", "label_tokens: keep (ids and labels carry the two special positions) | drop (they do not)")
	flag.StringVar(&o.cacheDir, "cache-dir", "", "the cache directory a load over a backend that runs from a cached file builds it into and finds it in; made where missing")
	flag.Float64Var(&o.threshold, "threshold", 0, "label_tokens with one score per token: sigmoid(score) > threshold labels 1")
	flag.StringVar(&o.backend, "backend", "", "own | mlx | llamacpp: the backend the load takes in place of the route; empty: routed")
	flag.StringVar(&o.weights, "weights", "", "the weights the load runs in place of the routed ones (f16); empty: routed")
	flag.StringVar(&o.kernelVariants, "kernel-variants", "", "the kernel variants of the own path: m2 | apple9:<kernel>,<kernel>; empty: the routing entry's")
	flag.Parse()
	if _, ok := backends[o.backend]; !ok {
		return o, fmt.Errorf("--backend %q is not own, mlx or llamacpp", o.backend)
	}
	if o.model == "" {
		return o, errors.New("--model is required")
	}
	if o.kind == kindGenerate {
		if o.limit != 0 {
			return o, errors.New("--limit is no setting of a generative model: a request's prompt and max_tokens are held to the model's context")
		}
		return o, nil
	}
	if o.limit <= 0 {
		return o, errors.New("--limit must be positive")
	}
	switch o.kind {
	case kindEmbed:
		if o.dimension <= 0 {
			return o, errors.New("--dimension must be positive")
		}
	case kindLabelTokens:
		if o.stride <= 0 || o.stride > o.limit-2 {
			return o, errors.New("--stride must lie in [1, limit-2]")
		}
		if o.lastWindow != "full" && o.lastWindow != "remainder" {
			return o, errors.New("--last-window must be full or remainder")
		}
		if o.special != "keep" && o.special != "drop" {
			return o, errors.New("--special-positions must be keep or drop")
		}
		if o.threshold < 0 || o.threshold > 1 {
			return o, errors.New("--threshold must lie in [0, 1]")
		}
	case kindLabelPairs:
	default:
		return o, fmt.Errorf("--kind %q is not embed, label_tokens, label_pairs or generate", o.kind)
	}
	return o, nil
}

// request is one line of a request set as the adapter forwards it.
type request struct {
	ID           string         `json:"id"`
	Role         string         `json:"role,omitempty"`
	Texts        []string       `json:"texts,omitempty"`
	Pairs        [][2]string    `json:"pairs,omitempty"`
	Messages     []message      `json:"messages,omitempty"`
	TemplateVars map[string]any `json:"template_vars,omitempty"`
	MaxTokens    int            `json:"max_tokens,omitempty"`
	Temperature  float64        `json:"temperature,omitempty"`
}

// message is one message of a generation request.
type message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type command struct {
	Op        string     `json:"op"`
	Requests  []request  `json:"requests,omitempty"`
	Sequences [][]uint32 `json:"sequences,omitempty"`
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "asirl-runner: %v\n", err)
		os.Exit(1)
	}
}

func run() error {
	if len(os.Args) == 2 && os.Args[1] == "--chip-class" {
		class, err := asirl.DeviceChipClass()
		if err != nil {
			return err
		}
		fmt.Println(class.String())
		return nil
	}
	o, err := parseOptions()
	if err != nil {
		return err
	}

	var model group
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
			loaded, err := newGroup(o)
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
			if err := reply(map[string]any{"ok": true, "version": asirl.Version(), "chip_class": model.chipClass().String(), "settings": model.settings(), "details": details(o, model.loaded())}); err != nil {
				return err
			}
		case "run", "single", "results", "first_piece", "scores":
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

// group is one model loaded for one kind of request: the embedder, the
// token labeller or the pair classifier.
type group interface {
	// compute runs one call over the request's items, all of them or the
	// first alone.
	compute(r request, firstOnly bool) error
	// results runs one call over the request's items and returns one entry
	// per item in the layout of bench/harness/raw.py.
	results(r request) ([]map[string]any, error)
	settings() map[string]any
	// chipClass is the chip class the model's load ran under (m2, m3),
	// which the info reply carries for the records (plan step 30).
	chipClass() asirl.ChipClass
	// loaded is the model, for what the info reply reads from it beside
	// the chip class (the backend's limits, layer plan step 8).
	loaded() *asirl.Model
	close()
}

// backends are the words of --backend and the backend each names; the
// empty word leaves the load to the router.
var backends = map[string]asirl.Backend{
	"":         asirl.BackendRouted,
	"own":      asirl.BackendOwn,
	"mlx":      asirl.BackendMLX,
	"llamacpp": asirl.BackendLlamaCpp,
}

func newGroup(o options) (group, error) {
	loadOptions := &asirl.LoadOptions{Backend: backends[o.backend], Weights: o.weights, KernelVariants: o.kernelVariants}
	if o.cacheDir != "" {
		if err := os.MkdirAll(o.cacheDir, 0o755); err != nil {
			return nil, fmt.Errorf("the cache directory %s: %w", o.cacheDir, err)
		}
		loadOptions.CacheDir = o.cacheDir
	}
	model, err := asirl.Load(o.model, loadOptions)
	if err != nil {
		return nil, fmt.Errorf("load %s: %w", o.model, err)
	}
	if kind := model.Kind().String(); kind != o.kind {
		model.Close()
		return nil, fmt.Errorf("%s is a model of the kind %s, not %s", o.model, kind, o.kind)
	}
	switch o.kind {
	case kindGenerate:
		return &generator{o: o, model: model}, nil
	case kindEmbed:
		if model.Dimension() != o.dimension {
			model.Close()
			return nil, fmt.Errorf("%s yields %d dimensions, the manifest records %d", o.model, model.Dimension(), o.dimension)
		}
		return &embedder{o: o, model: model}, nil
	case kindLabelTokens:
		return &labeller{o: o, model: model}, nil
	default:
		return &classifier{o: o, model: model}, nil
	}
}

// serve carries out run, single and results over the requests, and for a
// generative model run, first_piece and scores.
func serve(model group, cmd command) (any, error) {
	if g, ok := model.(*generator); ok {
		return g.serve(cmd)
	}
	switch cmd.Op {
	case "run":
		started := time.Now()
		outcomes := make([]map[string]string, 0, len(cmd.Requests))
		for _, r := range cmd.Requests {
			if err := model.compute(r, false); err != nil {
				return nil, fmt.Errorf("request %s: %w", r.ID, err)
			}
			outcomes = append(outcomes, map[string]string{"id": r.ID})
		}
		return map[string]any{"ok": true, "seconds": time.Since(started).Seconds(), "outcomes": outcomes}, nil
	case "single":
		seconds := make([]float64, 0, len(cmd.Requests))
		for _, r := range cmd.Requests {
			if len(r.Texts) == 0 && len(r.Pairs) == 0 {
				return nil, fmt.Errorf("request %s has no text and no pair", r.ID)
			}
			started := time.Now()
			if err := model.compute(r, true); err != nil {
				return nil, fmt.Errorf("request %s: %w", r.ID, err)
			}
			seconds = append(seconds, time.Since(started).Seconds())
		}
		return map[string]any{"ok": true, "seconds": seconds}, nil
	case "results":
		results := make([]map[string]any, 0, len(cmd.Requests))
		for _, r := range cmd.Requests {
			entries, err := model.results(r)
			if err != nil {
				return nil, fmt.Errorf("request %s: %w", r.ID, err)
			}
			results = append(results, entries...)
		}
		return map[string]any{"ok": true, "results": results}, nil
	}
	return nil, fmt.Errorf("unknown op %q", cmd.Op)
}

// firstOf is the request's texts, or its first text alone.
func firstOf(texts []string, firstOnly bool) []string {
	if firstOnly && len(texts) > 0 {
		return texts[:1]
	}
	return texts
}

// shortenedNote is the note of a result the runtime shortened.
func shortenedNote(what string, limit int) string {
	return fmt.Sprintf("over the limit of %d; asirl shortened the %s to its first %d tokens, special tokens kept", limit, what, limit)
}

// --- The embedder ----------------------------------------------------------------

type embedder struct {
	o     options
	model *asirl.Model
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
func (e *embedder) embed(r request, texts []string) (*asirl.EmbedResult, error) {
	prefix, err := e.prefix(r.Role)
	if err != nil {
		return nil, err
	}
	return e.model.Embed(texts, &asirl.EmbedOptions{Prefix: prefix, TokenLimit: e.o.limit})
}

func (e *embedder) compute(r request, firstOnly bool) error {
	_, err := e.embed(r, firstOf(r.Texts, firstOnly))
	return err
}

func (e *embedder) results(r request) ([]map[string]any, error) {
	result, err := e.embed(r, r.Texts)
	if err != nil {
		return nil, err
	}
	entries := make([]map[string]any, 0, len(result.Embeddings))
	for index, embedding := range result.Embeddings {
		entry := map[string]any{"request": r.ID, "index": index, "state": stateOK, "tokens": embedding.Tokens, "vector": embedding.Vector}
		if embedding.Shortened {
			entry["state"] = stateShortened
			entry["note"] = shortenedNote("text", e.o.limit)
		}
		entries = append(entries, entry)
	}
	return entries, nil
}

func (e *embedder) settings() map[string]any {
	return map[string]any{
		"kind":           kindEmbed,
		"interface":      "the Go package go/asirl over the C interface runtime/include/asirl.h, one Embed call per request",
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
		"build":          asirl.Build(),
	}
}

func (e *embedder) close() {
	_ = e.model.Close()
}

func (e *embedder) chipClass() asirl.ChipClass {
	return e.model.ChipClass()
}

func (e *embedder) loaded() *asirl.Model {
	return e.model
}

// --- The token labeller ----------------------------------------------------------

type labeller struct {
	o     options
	model *asirl.Model
}

func (l *labeller) labelOptions() *asirl.LabelOptions {
	return &asirl.LabelOptions{
		TokenLimit:           l.o.limit,
		Stride:               l.o.stride,
		LastWindowRemainder:  l.o.lastWindow == "remainder",
		DropSpecialPositions: l.o.special == "drop",
		Threshold:            float32(l.o.threshold),
	}
}

func (l *labeller) compute(r request, firstOnly bool) error {
	_, err := l.model.LabelTokens(firstOf(r.Texts, firstOnly), l.labelOptions())
	return err
}

func (l *labeller) results(r request) ([]map[string]any, error) {
	result, err := l.model.LabelTokens(r.Texts, l.labelOptions())
	if err != nil {
		return nil, err
	}
	entries := make([]map[string]any, 0, len(result.Texts))
	for index, text := range result.Texts {
		entry := map[string]any{"request": r.ID, "index": index, "state": stateOK, "tokens": len(text.IDs), "ids": text.IDs, "labels": text.Labels}
		if text.Shortened {
			entry["state"] = stateShortened
			entry["note"] = shortenedNote("text", l.o.limit)
		}
		entries = append(entries, entry)
	}
	return entries, nil
}

func (l *labeller) settings() map[string]any {
	return map[string]any{
		"kind":              kindLabelTokens,
		"interface":         "the Go package go/asirl over the C interface runtime/include/asirl.h, one LabelTokens call per request",
		"device":            "the default Metal device",
		"batching":          "the windows of a request's texts tokenised in parallel, sorted by length and packed into batches of 16 sequences, one command buffer each (runtime/src/pipeline)",
		"window":            l.o.limit,
		"stride":            l.o.stride,
		"last_window":       l.o.lastWindow,
		"special_positions": l.o.special,
		"threshold":         l.o.threshold,
		"label_rule":        "argmax over the averaged scores; with one score per token, sigmoid(averaged score) > threshold labels 1",
		"over_window":       "windows advanced by the stride, scores averaged where they overlap",
		"tokenizer":         "the model's tokenizer.json, read by the runtime",
		"memory_limit":      "the machine's own figure",
		"build":             asirl.Build(),
	}
}

func (l *labeller) close() {
	_ = l.model.Close()
}

func (l *labeller) chipClass() asirl.ChipClass {
	return l.model.ChipClass()
}

func (l *labeller) loaded() *asirl.Model {
	return l.model
}

// --- The generative model --------------------------------------------------------

type generator struct {
	o     options
	model *asirl.Model
}

// prompt is the request's conversation as the package takes it.
func (g *generator) prompt(r request) (asirl.Prompt, error) {
	if len(r.Messages) == 0 {
		return asirl.Prompt{}, errors.New("no messages")
	}
	messages := make([]asirl.Message, 0, len(r.Messages))
	for _, m := range r.Messages {
		messages = append(messages, asirl.Message{Role: m.Role, Content: m.Content})
	}
	return asirl.Prompt{Messages: messages, Variables: r.TemplateVars}, nil
}

// generateOptions are a request's options: its temperature (the sampler's
// seed fixed at 0, so a run at a temperature above 0 is repeatable) and
// max_tokens, with the end token not ending the generation (the token rule).
func (g *generator) generateOptions(r request) (*asirl.GenerateOptions, error) {
	if r.MaxTokens <= 0 {
		return nil, errors.New("max_tokens must be positive")
	}
	return &asirl.GenerateOptions{Temperature: float32(r.Temperature), MaxTokens: r.MaxTokens, IgnoreEndToken: true}, nil
}

func (g *generator) serve(cmd command) (any, error) {
	switch cmd.Op {
	case "run":
		started := time.Now()
		outcomes := make([]map[string]any, 0, len(cmd.Requests))
		for _, r := range cmd.Requests {
			outcome, err := g.generate(r)
			if err != nil {
				return nil, fmt.Errorf("request %s: %w", r.ID, err)
			}
			outcomes = append(outcomes, outcome)
		}
		return map[string]any{"ok": true, "seconds": time.Since(started).Seconds(), "outcomes": outcomes}, nil
	case "first_piece":
		seconds := make([]float64, 0, len(cmd.Requests))
		for _, r := range cmd.Requests {
			elapsed, err := g.firstPiece(r)
			if err != nil {
				return nil, fmt.Errorf("request %s: %w", r.ID, err)
			}
			seconds = append(seconds, elapsed)
		}
		return map[string]any{"ok": true, "seconds": seconds}, nil
	case "scores":
		tokens := make([][]uint32, 0, len(cmd.Sequences))
		for index, sequence := range cmd.Sequences {
			next, err := g.model.Score(sequence)
			if err != nil {
				return nil, fmt.Errorf("sequence %d: %w", index, err)
			}
			tokens = append(tokens, next)
		}
		return map[string]any{"ok": true, "tokens": tokens}, nil
	}
	return nil, fmt.Errorf("%s is no operation of a generative model; it serves run, first_piece and scores", cmd.Op)
}

// generate is one request through Generate, with its outcome.
func (g *generator) generate(r request) (map[string]any, error) {
	prompt, err := g.prompt(r)
	if err != nil {
		return nil, err
	}
	options, err := g.generateOptions(r)
	if err != nil {
		return nil, err
	}
	generated, err := g.model.Generate(prompt, options)
	if err != nil {
		return nil, err
	}
	return map[string]any{
		"id":               r.ID,
		"prompt_tokens":    generated.PromptTokens,
		"generated_tokens": generated.Tokens,
		"stop_cause":       generated.StopCause.String(),
		"details":          map[string]any{"generated_bytes": len(generated.Text)},
	}, nil
}

// firstPiece streams one request until its first non-empty piece and
// returns the seconds from the start of the request to it.
func (g *generator) firstPiece(r request) (float64, error) {
	started := time.Now()
	prompt, err := g.prompt(r)
	if err != nil {
		return 0, err
	}
	options, err := g.generateOptions(r)
	if err != nil {
		return 0, err
	}
	stream, err := g.model.GenerateStream(prompt, options)
	if err != nil {
		return 0, err
	}
	defer stream.Close()
	for {
		piece, done, err := stream.Next()
		if err != nil {
			return 0, err
		}
		if done {
			return 0, fmt.Errorf("no token of %d has a non-empty piece", r.MaxTokens)
		}
		if piece != "" {
			return time.Since(started).Seconds(), nil
		}
	}
}

func (g *generator) compute(request, bool) error {
	return errors.New("a generative model serves run, first_piece and scores")
}

func (g *generator) results(request) ([]map[string]any, error) {
	return nil, errors.New("a generative model serves run, first_piece and scores")
}

func (g *generator) settings() map[string]any {
	return map[string]any{
		"kind":      kindGenerate,
		"interface": "the Go package go/asirl over the C interface runtime/include/asirl.h, one Generate call per request, GenerateStream for the first piece, Score for the most likely tokens",
		"device":    "the default Metal device",
		"template":  "the model's chat_template.jinja rendered by the runtime's own template interpreter, the assistant's turn opened, the special tokens of tokenizer_config.json and the request's template_vars as variables",
		"tokenizer": "the model's tokenizer.json, read by the runtime; the rendered prompt tokenised without special tokens added",
		"sampling": map[string]any{
			"temperature": "the request's; 0 is greedy, the token with the highest score, the lowest id on an exact tie (runtime/src/pipeline/sampler.rs)",
			"seed":        0,
		},
		"loop":         "the runtime's own over the backend's decode seam: one prompt pass, then one step per generated token (runtime/src/pipeline/generate.rs)",
		"token_rule":   "the option to continue past the end token set: every request generates exactly max_tokens tokens and stops on the limit",
		"first_piece":  "the seconds from the start of a request to the first generated token whose piece is a non-empty string",
		"scores":       "the most likely next token after every position of a sequence from one prompt pass (Score)",
		"memory_limit": "the machine's own figure",
		"build":        asirl.Build(),
	}
}

func (g *generator) close() {
	_ = g.model.Close()
}

func (g *generator) chipClass() asirl.ChipClass {
	return g.model.ChipClass()
}

func (g *generator) loaded() *asirl.Model {
	return g.model
}

// --- The pair classifier ---------------------------------------------------------

type classifier struct {
	o     options
	model *asirl.Model
}

func (c *classifier) pairs(r request, firstOnly bool) []asirl.Pair {
	pairs := make([]asirl.Pair, 0, len(r.Pairs))
	for _, pair := range r.Pairs {
		pairs = append(pairs, asirl.Pair{First: pair[0], Second: pair[1]})
		if firstOnly {
			break
		}
	}
	return pairs
}

func (c *classifier) compute(r request, firstOnly bool) error {
	_, err := c.model.LabelPairs(c.pairs(r, firstOnly), &asirl.LabelOptions{TokenLimit: c.o.limit})
	return err
}

func (c *classifier) results(r request) ([]map[string]any, error) {
	result, err := c.model.LabelPairs(c.pairs(r, false), &asirl.LabelOptions{TokenLimit: c.o.limit})
	if err != nil {
		return nil, err
	}
	entries := make([]map[string]any, 0, len(result.Pairs))
	for index, pair := range result.Pairs {
		entry := map[string]any{"request": r.ID, "index": index, "state": stateOK, "tokens": pair.Tokens, "label": pair.Label, "probabilities": pair.Probabilities}
		if pair.Shortened {
			entry["state"] = stateShortened
			entry["note"] = shortenedNote("pair", c.o.limit)
		}
		entries = append(entries, entry)
	}
	return entries, nil
}

func (c *classifier) settings() map[string]any {
	return map[string]any{
		"kind":         kindLabelPairs,
		"interface":    "the Go package go/asirl over the C interface runtime/include/asirl.h, one LabelPairs call per request",
		"device":       "the default Metal device",
		"batching":     "the pairs of a request tokenised in parallel, sorted by length and packed into batches of 16 sequences, one command buffer each (runtime/src/pipeline)",
		"limit":        c.o.limit,
		"over_limit":   "shortened to the limit, the longer text giving first, special tokens kept",
		"label_rule":   "argmax over the scores; probabilities are the softmax",
		"tokenizer":    "the model's tokenizer.json, read by the runtime",
		"memory_limit": "the machine's own figure",
		"build":        asirl.Build(),
	}
}

func (c *classifier) close() {
	_ = c.model.Close()
}

func (c *classifier) chipClass() asirl.ChipClass {
	return c.model.ChipClass()
}

func (c *classifier) loaded() *asirl.Model {
	return c.model
}

// details names the program and the build for the record, and the backend
// the runtime takes with the limits it applied to the loaded model.
func details(o options, model *asirl.Model) map[string]any {
	return map[string]any{
		"program":    "bench/asirl-go",
		"go_version": runtime.Version(),
		"version":    asirl.Version(),
		"build":      asirl.Build(),
		"model_dir":  o.model,
		"backend":    backendDetails(model),
		"cache":      cacheDetails(o, model),
	}
}

// cacheDetails is the details entry "cache" (spec C5.9): the directory the
// load was given (null without one), how the load used it (unused, hit or
// built, asirl.Model.CacheState) and the build's seconds where it built
// (null otherwise).
func cacheDetails(o options, model *asirl.Model) map[string]any {
	entry := map[string]any{"dir": nil, "state": model.CacheState().String(), "build_seconds": nil}
	if o.cacheDir != "" {
		entry["dir"] = o.cacheDir
	}
	if model.CacheState() == asirl.CacheBuilt {
		entry["build_seconds"] = model.CacheBuildSeconds()
	}
	return entry
}

// The variables the runtime's MLX path reads (runtime/src/model/mod.rs,
// "The backend"): ASIRL_MLX_MASK_FORM its attention mask form,
// ASIRL_MLX_CACHE_MULTIPLE the cache rule in place of the one
// runtime/src/weights/budget.rs fixes, set only for the measurement the rule
// was chosen by (layer plan step 8). The MLX path reads its shader library
// from mlx.metallib beside this program, where `make asirl-go` places it.
// The library has no call that reports the mask form or the cache rule it
// took, so this program reports what the environment told the library; the
// backend, the route, the weights and the memory and cache limits it reads
// from the model (asirl.Model.Backend, Weights, BackendLimits).
const (
	backendMLX        = "mlx"
	maskFormVariable  = "ASIRL_MLX_MASK_FORM"
	cacheMultipleVar  = "ASIRL_MLX_CACHE_MULTIPLE"
	defaultMaskForm   = "per-sequence"
	backendMLXLoadAid = "runtime/src/mlx/encoder_bert_mlx.rs"
)

// backendDetails is the details entry "backend": the backend the load took,
// the route by which it took it, the weights it runs and the kernel
// variants its forward dispatches ("" off the own path), as the library
// reports them, and for the MLX path its mask form (the variable's value,
// else the default of MaskForm::DEFAULT in
// runtime/src/mlx/encoder_bert_mlx.rs, repeated here because the library
// does not report it), the cache rule the environment names (null: the
// library's own rule), and the memory and cache limits the library reports
// for the loaded model (null where it set none).
func backendDetails(model *asirl.Model) map[string]any {
	backend, route := model.Backend()
	entry := map[string]any{"backend": backend.String(), "route": route.String(), "weights": model.Weights(), "kernel_variants": model.KernelVariants(), "mask_form": nil, "cache_multiple": nil, "memory_limit_bytes": nil, "cache_limit_bytes": nil}
	if memory, cache, set := model.BackendLimits(); set {
		entry["memory_limit_bytes"] = memory
		entry["cache_limit_bytes"] = cache
	}
	if backend.String() != backendMLX {
		return entry
	}
	entry["mask_form_source"] = "the environment; the default is MaskForm::DEFAULT of " + backendMLXLoadAid
	if form := os.Getenv(maskFormVariable); form != "" {
		entry["mask_form"] = form
	} else {
		entry["mask_form"] = defaultMaskForm
	}
	if multiple := os.Getenv(cacheMultipleVar); multiple != "" {
		entry["cache_multiple"] = multiple
	}
	return entry
}
