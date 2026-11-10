package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"

	tokenizers "github.com/daulet/tokenizers"
	ort "github.com/yalue/onnxruntime_go"
)

const (
	kindEmbed       = "embed"
	kindLabelTokens = "label_tokens"
	kindLabelPairs  = "label_pairs"

	stateOK      = "ok"
	stateRefused = "refused"
	stateFailed  = "failed"
)

// runner is one model group. `each` walks the texts or pairs of a request,
// `compute` makes one call and drops its result, `result` makes one call and
// returns the entry of bench/harness/raw.py for it.
type runner interface {
	each(r request, f func(index int) error) error
	compute(r request, index int) error
	result(r request, index int) (map[string]any, error)
	settings() map[string]any
	close()
}

func newRunner(o options) (runner, error) {
	switch o.kind {
	case kindEmbed:
		return newEmbedder(o)
	case kindLabelTokens:
		return newLabeller(o)
	default:
		return newClassifier(o)
	}
}

// --- The session ---------------------------------------------------------------

// session wraps one ort.DynamicAdvancedSession with the graph's declared
// inputs in the order the session expects and the one output that is read.
type session struct {
	sess   *ort.DynamicAdvancedSession
	inputs []ort.InputOutputInfo
	output ort.InputOutputInfo
}

func openSession(modelPath string, pick func(outputs []ort.InputOutputInfo) (ort.InputOutputInfo, error)) (*session, error) {
	inputs, outputs, err := ort.GetInputOutputInfo(modelPath)
	if err != nil {
		return nil, fmt.Errorf("GetInputOutputInfo %s: %w", modelPath, err)
	}
	if len(outputs) == 0 {
		return nil, fmt.Errorf("%s exposes no outputs", modelPath)
	}
	output, err := pick(outputs)
	if err != nil {
		return nil, err
	}
	names := make([]string, len(inputs))
	for i, in := range inputs {
		names[i] = in.Name
	}
	// Default session options, as every session of ax-k2-1: the CPU provider
	// and the runtime's default threads.
	sess, err := ort.NewDynamicAdvancedSession(modelPath, names, []string{output.Name}, nil)
	if err != nil {
		return nil, fmt.Errorf("NewDynamicAdvancedSession %s: %w", modelPath, err)
	}
	return &session{sess: sess, inputs: inputs, output: output}, nil
}

func (s *session) inputNames() []string {
	names := make([]string, len(s.inputs))
	for i, in := range s.inputs {
		names[i] = in.Name
	}
	return names
}

func (s *session) input(name string) (ort.InputOutputInfo, bool) {
	for _, in := range s.inputs {
		if in.Name == name {
			return in, true
		}
	}
	return ort.InputOutputInfo{}, false
}

// run feeds the named tensors in the session's order and returns the output
// value, which the caller destroys. `preallocated` holds an output tensor
// for a float16 output, which the Go wrapper cannot allocate by itself.
func (s *session) run(values map[string]ort.Value, preallocated ort.Value) (ort.Value, error) {
	inputValues := make([]ort.Value, len(s.inputs))
	for i, in := range s.inputs {
		value, ok := values[in.Name]
		if !ok {
			return nil, fmt.Errorf("the graph declares the input %q, which this group does not feed", in.Name)
		}
		inputValues[i] = value
	}
	outputs := []ort.Value{preallocated}
	if err := s.sess.Run(inputValues, outputs); err != nil {
		return nil, fmt.Errorf("session.Run: %w", err)
	}
	return outputs[0], nil
}

func (s *session) close() {
	if s.sess != nil {
		_ = s.sess.Destroy()
		s.sess = nil
	}
}

// --- Embedders ---------------------------------------------------------------------

// embedder mirrors ax:codebase/go/pkg/rag/embedder.go and tokenizer.go: the
// tokenizer file with its truncation removed and its padding kept, the role
// prefix, int64 tensors, one Run per text, pooling and L2 normalisation in Go,
// and a text whose real tokens exceed the cap refused before any tensor is built.
type embedder struct {
	o         options
	s         *session
	tk        *tokenizers.Tokenizer
	hasTypeID bool
}

func newEmbedder(o options) (*embedder, error) {
	data, err := os.ReadFile(o.tokenizer)
	if err != nil {
		return nil, fmt.Errorf("tokenizer: %w", err)
	}
	untruncated, err := withoutTruncation(data)
	if err != nil {
		return nil, fmt.Errorf("tokenizer %s: %w", o.tokenizer, err)
	}
	tk, err := tokenizers.FromBytes(untruncated)
	if err != nil {
		return nil, fmt.Errorf("load tokenizer %s: %w", o.tokenizer, err)
	}
	s, err := openSession(o.model, func(outputs []ort.InputOutputInfo) (ort.InputOutputInfo, error) {
		// Standard sentence-transformer output is last_hidden_state; some
		// exports name it token_embeddings; else the first output.
		for _, out := range outputs {
			if out.Name == "last_hidden_state" || out.Name == "token_embeddings" {
				return out, nil
			}
		}
		return outputs[0], nil
	})
	if err != nil {
		tk.Close()
		return nil, err
	}
	for _, in := range s.inputs {
		switch in.Name {
		case "input_ids", "attention_mask", "token_type_ids":
		default:
			s.close()
			tk.Close()
			return nil, fmt.Errorf("unrecognised model input: %s", in.Name)
		}
	}
	_, hasTypeID := s.input("token_type_ids")
	return &embedder{o: o, s: s, tk: tk, hasTypeID: hasTypeID}, nil
}

// withoutTruncation sets the top-level `truncation` key of a tokenizer.json to
// null and leaves every other key as it is, as ax-k2-1 loads the file.
func withoutTruncation(data []byte) ([]byte, error) {
	var doc map[string]json.RawMessage
	if err := json.Unmarshal(data, &doc); err != nil {
		return nil, fmt.Errorf("not a JSON object: %w", err)
	}
	doc["truncation"] = json.RawMessage("null")
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(doc); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

func (e *embedder) each(r request, f func(int) error) error {
	for i := range r.Texts {
		if err := f(i); err != nil {
			return err
		}
	}
	return nil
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

// embed returns the vector, or no vector with the note of a refusal.
func (e *embedder) embed(role, text string) (vector []float32, tokens int, note string, err error) {
	prefix, err := e.prefix(role)
	if err != nil {
		return nil, 0, "", err
	}
	enc, err := e.tk.EncodeWithOptionsErr(prefix+text, true, tokenizers.WithReturnAttentionMask(), tokenizers.WithReturnTypeIDs())
	if err != nil {
		return nil, 0, "", fmt.Errorf("tokenizer encode: %w", err)
	}
	n := len(enc.IDs)
	if n == 0 {
		return nil, 0, "", errors.New("empty tokenization")
	}
	mask := enc.AttentionMask
	if len(mask) != n {
		mask = make([]uint32, n)
		for i := range mask {
			mask[i] = 1
		}
	}
	types := enc.TypeIDs
	if len(types) != n {
		types = make([]uint32, n)
	}
	real := 0
	for _, m := range mask {
		if m == 1 {
			real++
		}
	}
	if real > e.o.cap {
		return nil, real, fmt.Sprintf("%d tokens, over the cap of %d; ax-k2-1 refuses the text and embeds nothing", real, e.o.cap), nil
	}

	ids64 := make([]int64, n)
	mask64 := make([]int64, n)
	types64 := make([]int64, n)
	for i := range enc.IDs {
		ids64[i] = int64(enc.IDs[i])
		mask64[i] = int64(mask[i])
		types64[i] = int64(types[i])
	}
	shape := ort.NewShape(1, int64(n))
	idsTensor, err := ort.NewTensor(shape, ids64)
	if err != nil {
		return nil, 0, "", fmt.Errorf("NewTensor input_ids: %w", err)
	}
	defer func() { _ = idsTensor.Destroy() }()
	maskTensor, err := ort.NewTensor(shape, mask64)
	if err != nil {
		return nil, 0, "", fmt.Errorf("NewTensor attention_mask: %w", err)
	}
	defer func() { _ = maskTensor.Destroy() }()
	values := map[string]ort.Value{"input_ids": idsTensor, "attention_mask": maskTensor}
	if e.hasTypeID {
		typesTensor, err := ort.NewTensor(shape, types64)
		if err != nil {
			return nil, 0, "", fmt.Errorf("NewTensor token_type_ids: %w", err)
		}
		defer func() { _ = typesTensor.Destroy() }()
		values["token_type_ids"] = typesTensor
	}

	out, err := e.s.run(values, nil)
	if err != nil {
		return nil, 0, "", err
	}
	defer func() { _ = out.Destroy() }()
	tensor, ok := out.(*ort.Tensor[float32])
	if !ok {
		return nil, 0, "", fmt.Errorf("output is %T, want *Tensor[float32]", out)
	}
	outShape := tensor.GetShape()
	if len(outShape) != 3 {
		return nil, 0, "", fmt.Errorf("unexpected output rank %d", len(outShape))
	}
	hidden := int(outShape[2])
	if hidden != e.o.dimension {
		return nil, 0, "", fmt.Errorf("hidden=%d, want %d", hidden, e.o.dimension)
	}
	pooled, err := pool(e.o.pooling, tensor.GetData(), mask64, int(outShape[1]), hidden)
	if err != nil {
		return nil, 0, "", err
	}
	l2Normalise(pooled)
	return pooled, real, "", nil
}

func (e *embedder) compute(r request, index int) error {
	_, _, _, err := e.embed(r.Role, r.Texts[index])
	return err
}

func (e *embedder) result(r request, index int) (map[string]any, error) {
	vector, tokens, note, err := e.embed(r.Role, r.Texts[index])
	if err != nil {
		return nil, err
	}
	entry := map[string]any{"request": r.ID, "index": index, "state": stateOK, "tokens": tokens}
	if vector == nil {
		entry["state"] = stateRefused
		entry["note"] = note
		return entry, nil
	}
	entry["vector"] = vector
	return entry, nil
}

func (e *embedder) settings() map[string]any {
	return map[string]any{
		"kind":                 kindEmbed,
		"session_options":      "default (NewDynamicAdvancedSession with nil options)",
		"execution_provider":   "CPU, the default",
		"threads":              "the runtime's default",
		"tokenizer_truncation": "removed from the file",
		"tokenizer_padding":    "as the file has it",
		"tensors":              "int64 input_ids, attention_mask and, where declared, token_type_ids of shape [1, seq]",
		"inputs":               e.s.inputNames(),
		"output":               e.s.output.Name,
		"pooling":              e.o.pooling,
		"normalise":            "L2",
		"dimension":            e.o.dimension,
		"cap":                  e.o.cap,
		"over_cap":             "refused, never shortened",
		"query_prefix":         e.o.queryPrefix,
		"passage_prefix":       e.o.passagePrefix,
	}
}

func (e *embedder) close() {
	e.s.close()
	_ = e.tk.Close()
}

// pool reduces [1, seqLen, hidden] to one vector, as ax:pkg/rag/embedder.go does.
func pool(pooling string, out []float32, mask []int64, seqLen, hidden int) ([]float32, error) {
	if len(out) < seqLen*hidden {
		return nil, fmt.Errorf("output holds %d values, want %d", len(out), seqLen*hidden)
	}
	pooled := make([]float32, hidden)
	if pooling == "cls" {
		copy(pooled, out[:hidden])
		return pooled, nil
	}
	var valid float32
	for s := 0; s < seqLen; s++ {
		if s >= len(mask) || mask[s] == 0 {
			continue
		}
		valid++
		base := s * hidden
		for h := 0; h < hidden; h++ {
			pooled[h] += out[base+h]
		}
	}
	if valid == 0 {
		return pooled, nil
	}
	for h := range pooled {
		pooled[h] /= valid
	}
	return pooled, nil
}

func l2Normalise(v []float32) {
	var sq float64
	for _, x := range v {
		sq += float64(x) * float64(x)
	}
	if sq == 0 {
		return
	}
	inv := float32(1.0 / math.Sqrt(sq))
	for i := range v {
		v[i] *= inv
	}
}

// --- Token-label models ------------------------------------------------------

// labeller mirrors ax:codebase/go/pkg/satchunk/sat_onnx.go and
// ax:codebase/go/pkg/pseudonym/onnxrec/recogniser.go: the text tokenised
// without special tokens, windows of `window - 2` tokens advanced by the
// stride, each run as [CLS] + ids + [SEP] with an all-ones mask whose element
// type follows the graph's declaration, the scores averaged where windows
// overlap, and the label per token from the averaged score.
type labeller struct {
	o          options
	s          *session
	tk         *tokenizers.Tokenizer
	clsID      int64
	sepID      int64
	maskType   ort.TensorElementDataType
	outFloat16 bool
	width      int
}

func newLabeller(o options) (*labeller, error) {
	tk, err := tokenizers.FromFile(o.tokenizer)
	if err != nil {
		return nil, fmt.Errorf("load tokenizer %s: %w", o.tokenizer, err)
	}
	probe := tk.EncodeWithOptions("a", true)
	if len(probe.IDs) < 2 {
		tk.Close()
		return nil, fmt.Errorf("tokenizer %s adds no CLS/SEP special tokens", o.tokenizer)
	}
	s, err := openSession(o.model, pickLogits)
	if err != nil {
		tk.Close()
		return nil, err
	}
	for _, in := range s.inputs {
		if in.Name != "input_ids" && in.Name != "attention_mask" {
			s.close()
			tk.Close()
			return nil, fmt.Errorf("unrecognised model input %q", in.Name)
		}
	}
	mask, ok := s.input("attention_mask")
	if !ok {
		s.close()
		tk.Close()
		return nil, errors.New("the graph declares no attention_mask")
	}
	width := 0
	if n := len(s.output.Dimensions); n == 3 {
		width = int(s.output.Dimensions[2])
	}
	if width <= 0 {
		s.close()
		tk.Close()
		return nil, fmt.Errorf("the logits output declares the dimensions %v, want [batch, seq, labels] with a fixed label count", s.output.Dimensions)
	}
	return &labeller{
		o:          o,
		s:          s,
		tk:         tk,
		clsID:      int64(probe.IDs[0]),
		sepID:      int64(probe.IDs[len(probe.IDs)-1]),
		maskType:   mask.DataType,
		outFloat16: s.output.DataType == ort.TensorElementDataTypeFloat16,
		width:      width,
	}, nil
}

func pickLogits(outputs []ort.InputOutputInfo) (ort.InputOutputInfo, error) {
	for _, out := range outputs {
		if out.Name == "logits" {
			return out, nil
		}
	}
	return outputs[0], nil
}

func (l *labeller) each(r request, f func(int) error) error {
	for i := range r.Texts {
		if err := f(i); err != nil {
			return err
		}
	}
	return nil
}

// runWindow runs [CLS] + ids + [SEP] and returns one row of scores per
// position of the chunk, the two special positions included.
func (l *labeller) runWindow(ids []int64) ([][]float32, error) {
	chunk := make([]int64, 0, len(ids)+2)
	chunk = append(chunk, l.clsID)
	chunk = append(chunk, ids...)
	chunk = append(chunk, l.sepID)
	seq := len(chunk)
	shape := ort.NewShape(1, int64(seq))
	idsTensor, err := ort.NewTensor(shape, chunk)
	if err != nil {
		return nil, fmt.Errorf("NewTensor input_ids: %w", err)
	}
	defer func() { _ = idsTensor.Destroy() }()
	maskTensor, err := onesTensor(shape, seq, l.maskType)
	if err != nil {
		return nil, err
	}
	defer func() { _ = maskTensor.Destroy() }()

	var preallocated ort.Value
	if l.outFloat16 {
		// The Go wrapper sizes an auto-allocated float16 output by element
		// count, not byte count, so the output is allocated here.
		preallocated, err = ort.NewCustomDataTensor(ort.NewShape(1, int64(seq), int64(l.width)), make([]byte, 2*seq*l.width), ort.TensorElementDataTypeFloat16)
		if err != nil {
			return nil, fmt.Errorf("NewCustomDataTensor logits: %w", err)
		}
	}
	out, err := l.s.run(map[string]ort.Value{"input_ids": idsTensor, "attention_mask": maskTensor}, preallocated)
	if err != nil {
		if preallocated != nil {
			_ = preallocated.Destroy()
		}
		return nil, err
	}
	defer func() { _ = out.Destroy() }()
	rows, err := readRows(out, seq, l.width)
	if err != nil {
		return nil, err
	}
	return rows, nil
}

// label tokenises one text and labels every token through the windows.
func (l *labeller) label(text string) (ids []int64, labels []int, err error) {
	enc := l.tk.EncodeWithOptions(text, false)
	n := len(enc.IDs)
	if n == 0 {
		return nil, nil, errors.New("the text encodes to no tokens")
	}
	tokenIDs := make([]int64, n)
	for i, v := range enc.IDs {
		tokenIDs[i] = int64(v)
	}
	// Slot 0 is the CLS position, slots 1..n the tokens, slot n+1 the SEP
	// position; the two special slots are read from the windows that hold
	// the start and the end of the text.
	sum := make([][]float64, n+2)
	for i := range sum {
		sum[i] = make([]float64, l.width)
	}
	cnt := make([]float64, n+2)
	add := func(slot int, row []float32) {
		for j, v := range row {
			sum[slot][j] += float64(v)
		}
		cnt[slot]++
	}

	body := l.o.window - 2
	for start := 0; start < n; start += l.o.stride {
		end := start + body
		last := false
		if end >= n {
			end = n
			last = true
			if l.o.lastWindow == "full" {
				start = max(end-body, 0)
			}
		}
		rows, err := l.runWindow(tokenIDs[start:end])
		if err != nil {
			return nil, nil, err
		}
		if start == 0 {
			add(0, rows[0])
		}
		for i, row := range rows[1 : len(rows)-1] {
			add(start+i+1, row)
		}
		if end == n {
			add(n+1, rows[len(rows)-1])
		}
		if last {
			break
		}
	}

	all := make([]int, n+2)
	for slot := range all {
		if cnt[slot] == 0 {
			return nil, nil, fmt.Errorf("position %d is covered by no window", slot)
		}
		row := sum[slot]
		if l.width == 1 {
			if sigmoid(row[0]/cnt[slot]) > l.o.threshold {
				all[slot] = 1
			}
			continue
		}
		best := 0
		for j := 1; j < l.width; j++ {
			if row[j] > row[best] {
				best = j
			}
		}
		all[slot] = best
	}
	if l.o.special == "keep" {
		ids = append(append(append(make([]int64, 0, n+2), l.clsID), tokenIDs...), l.sepID)
		return ids, all, nil
	}
	return tokenIDs, all[1 : n+1], nil
}

func (l *labeller) compute(r request, index int) error {
	_, _, err := l.label(r.Texts[index])
	return err
}

func (l *labeller) result(r request, index int) (map[string]any, error) {
	ids, labels, err := l.label(r.Texts[index])
	if err != nil {
		return nil, err
	}
	return map[string]any{"request": r.ID, "index": index, "state": stateOK, "tokens": len(ids), "ids": ids, "labels": labels}, nil
}

func (l *labeller) settings() map[string]any {
	rule := "argmax over the averaged scores"
	if l.width == 1 {
		rule = fmt.Sprintf("sigmoid(averaged score) > %g labels 1", l.o.threshold)
	}
	return map[string]any{
		"kind":               kindLabelTokens,
		"session_options":    "default (NewDynamicAdvancedSession with nil options)",
		"execution_provider": "CPU, the default",
		"threads":            "the runtime's default",
		"tokenizer":          "the file as it is; texts encoded without special tokens",
		"inputs":             l.s.inputNames(),
		"output":             l.s.output.Name,
		"window":             l.o.window,
		"stride":             l.o.stride,
		"last_window":        l.o.lastWindow,
		"mask":               "all ones, element type " + l.maskType.String(),
		"logits_type":        l.s.output.DataType.String(),
		"labels":             l.width,
		"label_rule":         rule,
		"special_positions":  l.o.special,
		"over_window":        "windows advanced by the stride, scores averaged where they overlap",
	}
}

func (l *labeller) close() {
	l.s.close()
	_ = l.tk.Close()
}

func sigmoid(x float64) float64 { return 1.0 / (1.0 + math.Exp(-x)) }

// --- The classifier --------------------------------------------------------------

// classifier mirrors ax:codebase/go/pkg/exclusion/nli/classifier.go: one pair
// per call as <s> premise </s></s> hypothesis </s>, the token ids of each
// distinct hypothesis encoded once and cached, an all-ones int64 mask, a pair
// over the limit refused, and the softmax over the logits.
type classifier struct {
	o          options
	s          *session
	tk         *tokenizers.Tokenizer
	clsID      int64
	sepID      int64
	hypotheses map[string][]int64
	width      int
}

func newClassifier(o options) (*classifier, error) {
	tk, err := tokenizers.FromFile(o.tokenizer)
	if err != nil {
		return nil, fmt.Errorf("load tokenizer %s: %w", o.tokenizer, err)
	}
	probe, _, err := tk.EncodeErr("a", true)
	if err != nil || len(probe) < 2 {
		tk.Close()
		return nil, fmt.Errorf("tokenizer %s adds no <s>/</s> special tokens (err %v)", o.tokenizer, err)
	}
	s, err := openSession(o.model, pickLogits)
	if err != nil {
		tk.Close()
		return nil, err
	}
	for _, in := range s.inputs {
		if in.Name != "input_ids" && in.Name != "attention_mask" {
			s.close()
			tk.Close()
			return nil, fmt.Errorf("the graph declares the input %q; the classifier feeds input_ids and attention_mask", in.Name)
		}
		if in.DataType != ort.TensorElementDataTypeInt64 {
			s.close()
			tk.Close()
			return nil, fmt.Errorf("input %q has element type %v, want int64", in.Name, in.DataType)
		}
	}
	width := 0
	if n := len(s.output.Dimensions); n == 2 {
		width = int(s.output.Dimensions[1])
	}
	if width <= 0 {
		s.close()
		tk.Close()
		return nil, fmt.Errorf("the logits output declares the dimensions %v, want [batch, labels]", s.output.Dimensions)
	}
	return &classifier{
		o:          o,
		s:          s,
		tk:         tk,
		clsID:      int64(probe[0]),
		sepID:      int64(probe[len(probe)-1]),
		hypotheses: map[string][]int64{},
		width:      width,
	}, nil
}

func (c *classifier) each(r request, f func(int) error) error {
	for i := range r.Pairs {
		if err := f(i); err != nil {
			return err
		}
	}
	return nil
}

func (c *classifier) encode(text string) ([]int64, error) {
	raw, _, err := c.tk.EncodeErr(text, false)
	if err != nil {
		return nil, fmt.Errorf("tokenize: %w", err)
	}
	ids := make([]int64, len(raw))
	for i, v := range raw {
		ids[i] = int64(v)
	}
	return ids, nil
}

func (c *classifier) hypothesis(text string) ([]int64, error) {
	if ids, ok := c.hypotheses[text]; ok {
		return ids, nil
	}
	ids, err := c.encode(text)
	if err != nil {
		return nil, err
	}
	if len(ids) == 0 {
		return nil, errors.New("the hypothesis encodes to no tokens")
	}
	c.hypotheses[text] = ids
	return ids, nil
}

// score returns the label and the class probabilities, or no probabilities
// with the note of a refusal.
func (c *classifier) score(premise, hypothesis string) (label int, probabilities []float32, tokens int, note string, err error) {
	p, err := c.encode(premise)
	if err != nil {
		return 0, nil, 0, "", err
	}
	if len(p) == 0 {
		return 0, nil, 0, "", errors.New("the premise encodes to no tokens")
	}
	h, err := c.hypothesis(hypothesis)
	if err != nil {
		return 0, nil, 0, "", err
	}
	ids := make([]int64, 0, len(p)+len(h)+4)
	ids = append(ids, c.clsID)
	ids = append(ids, p...)
	ids = append(ids, c.sepID, c.sepID)
	ids = append(ids, h...)
	ids = append(ids, c.sepID)
	if len(ids) > c.o.maxSeq {
		return 0, nil, len(ids), fmt.Sprintf("the pair is %d tokens (premise %d, hypothesis %d), over the limit of %d; ax-k2-1 refuses the pair", len(ids), len(p), len(h), c.o.maxSeq), nil
	}

	shape := ort.NewShape(1, int64(len(ids)))
	idsTensor, err := ort.NewTensor(shape, ids)
	if err != nil {
		return 0, nil, 0, "", fmt.Errorf("NewTensor input_ids: %w", err)
	}
	defer func() { _ = idsTensor.Destroy() }()
	maskTensor, err := onesTensor(shape, len(ids), ort.TensorElementDataTypeInt64)
	if err != nil {
		return 0, nil, 0, "", err
	}
	defer func() { _ = maskTensor.Destroy() }()
	out, err := c.s.run(map[string]ort.Value{"input_ids": idsTensor, "attention_mask": maskTensor}, nil)
	if err != nil {
		return 0, nil, 0, "", err
	}
	defer func() { _ = out.Destroy() }()
	rows, err := readRows(out, 1, c.width)
	if err != nil {
		return 0, nil, 0, "", err
	}
	logits := rows[0]
	probabilities = softmax(logits)
	label = 0
	for j := 1; j < len(logits); j++ {
		if logits[j] > logits[label] {
			label = j
		}
	}
	return label, probabilities, len(ids), "", nil
}

func (c *classifier) compute(r request, index int) error {
	_, _, _, _, err := c.score(r.Pairs[index][0], r.Pairs[index][1])
	return err
}

func (c *classifier) result(r request, index int) (map[string]any, error) {
	label, probabilities, tokens, note, err := c.score(r.Pairs[index][0], r.Pairs[index][1])
	if err != nil {
		return nil, err
	}
	entry := map[string]any{"request": r.ID, "index": index, "state": stateOK, "tokens": tokens}
	if probabilities == nil {
		entry["state"] = stateRefused
		entry["note"] = note
		return entry, nil
	}
	entry["label"] = label
	entry["probabilities"] = probabilities
	return entry, nil
}

func (c *classifier) settings() map[string]any {
	return map[string]any{
		"kind":               kindLabelPairs,
		"session_options":    "default (NewDynamicAdvancedSession with nil options)",
		"execution_provider": "CPU, the default",
		"threads":            "the runtime's default",
		"tokenizer":          "the file as it is; premise and hypothesis encoded without special tokens",
		"pair":               "<s> premise </s></s> hypothesis </s>",
		"hypotheses":         "the token ids of each distinct hypothesis encoded once and cached",
		"inputs":             c.s.inputNames(),
		"output":             c.s.output.Name,
		"mask":               "all ones, int64",
		"max_seq":            c.o.maxSeq,
		"over_limit":         "refused, never shortened",
		"labels":             c.width,
		"label_rule":         "argmax over the logits; probabilities are the softmax",
	}
}

func (c *classifier) close() {
	c.s.close()
	_ = c.tk.Close()
}

func softmax(logits []float32) []float32 {
	maxL := float64(logits[0])
	for _, v := range logits[1:] {
		if float64(v) > maxL {
			maxL = float64(v)
		}
	}
	var sum float64
	exps := make([]float64, len(logits))
	for j, v := range logits {
		exps[j] = math.Exp(float64(v) - maxL)
		sum += exps[j]
	}
	out := make([]float32, len(logits))
	for j := range exps {
		out[j] = float32(exps[j] / sum)
	}
	return out
}
