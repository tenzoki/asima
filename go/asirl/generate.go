package asirl

/*
#include <stdlib.h>
#include "asirl.h"
*/
import "C"

import (
	"encoding/json"
	"fmt"
	"sort"
	"strings"
	"unsafe"
)

// Message is one message of a chat conversation.
type Message struct {
	// Role is system, user or assistant.
	Role string
	// Content is the message's text.
	Content string
	// ReasoningContent is an assistant turn's reasoning, which a template
	// may render apart from the content; "" for none.
	ReasoningContent string
}

// Prompt is what a generation starts from: Text, or Messages with
// Variables. A conversation is rendered by the runtime's own interpreter of
// the model's published chat_template.jinja, with the assistant's turn
// opened, the special tokens of tokenizer_config.json and Variables, each
// encoded as JSON (the 9B's {"enable_thinking": false}); a text is
// tokenised as the model's tokenizer prescribes.
type Prompt struct {
	Text      string
	Messages  []Message
	Variables map[string]any
}

// GenerateOptions is what a caller may set for a generation. The zero
// value is greedy decoding with no penalty, no stop sequence and as many
// tokens as the context leaves, ending on the model's end token. The
// controls act in this order: repetition penalty, temperature, top-k,
// top-p (runtime/src/pipeline/sampler.rs).
type GenerateOptions struct {
	// Temperature 0 is greedy decoding: the same request gives the same
	// text on every run. Above 0 a token is drawn from the softmax of the
	// scores divided by it.
	Temperature float32
	// TopK keeps the TopK most likely tokens for a draw; 0 keeps all.
	TopK int
	// TopP keeps the smallest set of the most likely tokens whose
	// probabilities reach it, in (0, 1]; 0 keeps all.
	TopP float32
	// RepetitionPenalty divides the score of a token already seen where it
	// is positive and multiplies it where it is not; 0 is none.
	RepetitionPenalty float32
	// Seed seeds the draw at a temperature above 0.
	Seed uint64
	// MaxTokens is the most tokens to generate; 0: what the context leaves.
	MaxTokens int
	// Stop holds the stop sequences: the generation ends where the text
	// holds one, and the text ends before it.
	Stop []string
	// IgnoreEndToken continues past the end token, so that the generation
	// ends on a stop sequence or on MaxTokens alone.
	IgnoreEndToken bool
}

// StopCause is why a generation ended, the integer of the C interface's
// ASIRL_STOP_* constants.
type StopCause int32

// The stop causes of the C interface, by number.
const (
	// StopNone: the generation runs.
	StopNone StopCause = 0
	// StopEndToken: an end token of the model was generated.
	StopEndToken StopCause = 1
	// StopSequence: a stop sequence was found.
	StopSequence StopCause = 2
	// StopLimit: MaxTokens tokens were generated.
	StopLimit StopCause = 3
)

var stopCauseNames = map[StopCause]string{
	StopNone:     "none",
	StopEndToken: "end_token",
	StopSequence: "stop_sequence",
	StopLimit:    "limit",
}

// String names the cause as the harness names it (none, end_token,
// stop_sequence, limit); an unknown number is printed as such.
func (s StopCause) String() string {
	if name, ok := stopCauseNames[s]; ok {
		return name
	}
	return fmt.Sprintf("stop cause %d", int32(s))
}

// Generation is a complete generation: the text, the prompt's tokens, the
// tokens generated (an end token included) and why it ended.
type Generation struct {
	Text         string
	PromptTokens int
	Tokens       int
	StopCause    StopCause
}

// cPrompt is the prompt in C memory, with the function that frees it. A
// string holding a NUL character is refused with CodeArgument.
func cPrompt(prompt Prompt) (*C.asirl_prompt, func(), error) {
	if prompt.Text != "" && (len(prompt.Messages) > 0 || len(prompt.Variables) > 0) {
		return nil, nil, &Error{Code: CodeArgument, Message: "a prompt is Text or Messages, not both"}
	}
	var allocated []unsafe.Pointer
	free := func() {
		for _, pointer := range allocated {
			C.free(pointer)
		}
	}
	text := func(value, what string) (*C.char, error) {
		if strings.ContainsRune(value, 0) {
			return nil, &Error{Code: CodeArgument, Message: what + " holds a NUL character"}
		}
		pointer := C.CString(value)
		allocated = append(allocated, unsafe.Pointer(pointer))
		return pointer, nil
	}
	block := func(size uintptr) unsafe.Pointer {
		pointer := C.calloc(1, C.size_t(size))
		allocated = append(allocated, pointer)
		return pointer
	}
	cPrompt := (*C.asirl_prompt)(block(unsafe.Sizeof(C.asirl_prompt{})))
	fail := func(err error) (*C.asirl_prompt, func(), error) {
		free()
		return nil, nil, err
	}
	if prompt.Text != "" {
		pointer, err := text(prompt.Text, "prompt.Text")
		if err != nil {
			return fail(err)
		}
		cPrompt.text = pointer
		return cPrompt, free, nil
	}
	if len(prompt.Messages) > 0 {
		messages := unsafe.Slice((*C.asirl_message)(block(unsafe.Sizeof(C.asirl_message{})*uintptr(len(prompt.Messages)))), len(prompt.Messages))
		for index, message := range prompt.Messages {
			var err error
			if messages[index].role, err = text(message.Role, fmt.Sprintf("prompt.Messages[%d].Role", index)); err != nil {
				return fail(err)
			}
			if messages[index].content, err = text(message.Content, fmt.Sprintf("prompt.Messages[%d].Content", index)); err != nil {
				return fail(err)
			}
			if message.ReasoningContent != "" {
				if messages[index].reasoning_content, err = text(message.ReasoningContent, fmt.Sprintf("prompt.Messages[%d].ReasoningContent", index)); err != nil {
					return fail(err)
				}
			}
		}
		cPrompt.messages = &messages[0]
		cPrompt.message_count = C.size_t(len(messages))
	}
	if len(prompt.Variables) > 0 {
		names := make([]string, 0, len(prompt.Variables))
		for name := range prompt.Variables {
			names = append(names, name)
		}
		sort.Strings(names)
		variables := unsafe.Slice((*C.asirl_template_variable)(block(unsafe.Sizeof(C.asirl_template_variable{})*uintptr(len(names)))), len(names))
		for index, name := range names {
			encoded, err := json.Marshal(prompt.Variables[name])
			if err != nil {
				return fail(&Error{Code: CodeArgument, Message: fmt.Sprintf("prompt.Variables[%q] cannot be encoded as JSON: %v", name, err)})
			}
			if variables[index].name, err = text(name, "a name of prompt.Variables"); err != nil {
				return fail(err)
			}
			if variables[index].value_json, err = text(string(encoded), fmt.Sprintf("prompt.Variables[%q]", name)); err != nil {
				return fail(err)
			}
		}
		cPrompt.variables = &variables[0]
		cPrompt.variable_count = C.size_t(len(variables))
	}
	return cPrompt, free, nil
}

// cGenerateOptions is the options as the C struct, with the function that
// frees the stop sequences.
func cGenerateOptions(options *GenerateOptions) (C.asirl_generate_options, func(), error) {
	var cOptions C.asirl_generate_options
	if options == nil {
		return cOptions, func() {}, nil
	}
	if options.TopK < 0 || options.MaxTokens < 0 {
		return cOptions, nil, &Error{Code: CodeArgument, Message: "options.TopK and options.MaxTokens are not negative"}
	}
	stop, free, err := cStrings(options.Stop, "options.Stop")
	if err != nil {
		return cOptions, nil, err
	}
	// The array of stop pointers is copied into C memory, so that the
	// options struct, which C reads, holds no Go pointer.
	var cStop unsafe.Pointer
	if len(options.Stop) > 0 {
		size := unsafe.Sizeof((*C.char)(nil)) * uintptr(len(options.Stop))
		cStop = C.malloc(C.size_t(size))
		copy(unsafe.Slice((**C.char)(cStop), len(options.Stop)), unsafe.Slice(stop, len(options.Stop)))
	}
	cOptions.temperature = C.float(options.Temperature)
	cOptions.top_k = C.uint32_t(options.TopK)
	cOptions.top_p = C.float(options.TopP)
	cOptions.repetition_penalty = C.float(options.RepetitionPenalty)
	cOptions.seed = C.uint64_t(options.Seed)
	cOptions.max_tokens = C.size_t(options.MaxTokens)
	cOptions.stop = (**C.char)(cStop)
	cOptions.stop_count = C.size_t(len(options.Stop))
	if options.IgnoreEndToken {
		cOptions.ignore_end_token = 1
	}
	return cOptions, func() {
		free()
		if cStop != nil {
			C.free(cStop)
		}
	}, nil
}

// generationText is the text a generation holds so far.
func generationText(raw *C.asirl_generation) string {
	var length C.size_t
	text := C.asirl_generation_text(raw, &length)
	return C.GoStringN(text, C.int(length))
}

// Generate generates from prompt to the end and returns the text with the
// token count and the stop cause. options may be nil. An encoder returns
// an error of CodeArgument. One generation runs on a model at a time: a
// call while another generation or a stream is running on the model waits
// for it.
func (m *Model) Generate(prompt Prompt, options *GenerateOptions) (*Generation, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.handle == nil {
		return nil, errClosed
	}
	cPromptValue, freePrompt, err := cPrompt(prompt)
	if err != nil {
		return nil, err
	}
	defer freePrompt()
	cOptions, freeOptions, err := cGenerateOptions(options)
	if err != nil {
		return nil, err
	}
	defer freeOptions()
	var raw *C.asirl_generation
	var rawError *C.asirl_error
	status := C.asirl_generate(m.handle, cPromptValue, &cOptions, &raw, &rawError)
	if status != C.ASIRL_OK {
		return nil, takeError(status, rawError)
	}
	defer C.asirl_generation_release(raw)
	return &Generation{
		Text:         generationText(raw),
		PromptTokens: int(C.asirl_generation_prompt_tokens(raw)),
		Tokens:       int(C.asirl_generation_token_count(raw)),
		StopCause:    StopCause(C.asirl_generation_stop_cause(raw)),
	}, nil
}

// Stream is a generation pulled piece by piece. It holds the model until
// it ends or is closed: Close of the model waits for it, and another
// generation on the model waits too, so a stream that is not read to its
// end is closed.
type Stream struct {
	model        *Model
	raw          *C.asirl_generation
	promptTokens int
	tokens       int
	cause        StopCause
	text         strings.Builder
}

// GenerateStream starts a stream: the prompt is rendered and tokenised and
// its prompt pass runs before it returns. options may be nil.
func (m *Model) GenerateStream(prompt Prompt, options *GenerateOptions) (*Stream, error) {
	m.mu.RLock()
	if m.handle == nil {
		m.mu.RUnlock()
		return nil, errClosed
	}
	cPromptValue, freePrompt, err := cPrompt(prompt)
	if err != nil {
		m.mu.RUnlock()
		return nil, err
	}
	defer freePrompt()
	cOptions, freeOptions, err := cGenerateOptions(options)
	if err != nil {
		m.mu.RUnlock()
		return nil, err
	}
	defer freeOptions()
	var raw *C.asirl_generation
	var rawError *C.asirl_error
	status := C.asirl_generate_start(m.handle, cPromptValue, &cOptions, &raw, &rawError)
	if status != C.ASIRL_OK {
		m.mu.RUnlock()
		return nil, takeError(status, rawError)
	}
	// The read lock stays held until the stream ends or is closed.
	return &Stream{model: m, raw: raw, promptTokens: int(C.asirl_generation_prompt_tokens(raw))}, nil
}

// Next generates the next token and returns its piece, which may be empty
// while a character or a possible stop sequence is held back; done is true
// once the generation has ended and every piece was returned, and the
// stream has then let go of the model. An error ends the stream.
func (s *Stream) Next() (piece string, done bool, err error) {
	if s.raw == nil {
		return "", true, nil
	}
	var cPiece C.asirl_piece
	var rawError *C.asirl_error
	status := C.asirl_generate_next(s.raw, &cPiece, &rawError)
	switch status {
	case C.ASIRL_OK:
		piece = C.GoStringN(cPiece.text, C.int(cPiece.length))
		s.text.WriteString(piece)
		s.tokens = int(C.asirl_generation_token_count(s.raw))
		return piece, false, nil
	case C.ASIRL_DONE:
		s.finish()
		return "", true, nil
	default:
		err = takeError(status, rawError)
		s.finish()
		return "", true, err
	}
}

// finish reads the counts, releases the generation and the model.
func (s *Stream) finish() {
	if s.raw == nil {
		return
	}
	s.tokens = int(C.asirl_generation_token_count(s.raw))
	s.cause = StopCause(C.asirl_generation_stop_cause(s.raw))
	C.asirl_generation_release(s.raw)
	s.raw = nil
	s.model.mu.RUnlock()
}

// Close ends the stream where it stands; a second Close does nothing.
func (s *Stream) Close() error {
	s.finish()
	return nil
}

// PromptTokens returns the tokens of the prompt.
func (s *Stream) PromptTokens() int {
	return s.promptTokens
}

// TokenCount returns the tokens generated so far, an end token included.
func (s *Stream) TokenCount() int {
	return s.tokens
}

// StopCause returns why the generation ended, StopNone while it runs.
func (s *Stream) StopCause() StopCause {
	if s.raw != nil {
		return StopCause(C.asirl_generation_stop_cause(s.raw))
	}
	return s.cause
}

// Text returns the pieces returned so far, joined.
func (s *Stream) Text() string {
	return s.text.String()
}

// Score returns, for a sequence of token ids, the most likely next token
// after each of its positions, from one prompt pass with nothing sampled:
// the measurement of the closeness of generated text, which the harness
// reads through this package. An encoder returns an error of CodeArgument.
func (m *Model) Score(ids []uint32) ([]uint32, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.handle == nil {
		return nil, errClosed
	}
	if len(ids) == 0 {
		return nil, &Error{Code: CodeArgument, Message: "a sequence of no tokens"}
	}
	// Both arrays in C memory: the call may run for seconds, and the ids are
	// copied once either way.
	size := C.size_t(unsafe.Sizeof(C.uint32_t(0))) * C.size_t(len(ids))
	cIDs := C.malloc(size)
	defer C.free(cIDs)
	cNext := C.malloc(size)
	defer C.free(cNext)
	copy(unsafe.Slice((*uint32)(cIDs), len(ids)), ids)
	var rawError *C.asirl_error
	status := C.asirl_score(m.handle, (*C.uint32_t)(cIDs), C.size_t(len(ids)), (*C.uint32_t)(cNext), &rawError)
	if status != C.ASIRL_OK {
		return nil, takeError(status, rawError)
	}
	next := make([]uint32, len(ids))
	copy(next, unsafe.Slice((*uint32)(cNext), len(ids)))
	return next, nil
}
