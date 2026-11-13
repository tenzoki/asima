package asima

/*
#include <stdlib.h>
#include "asima.h"
*/
import "C"

import (
	"fmt"
	"strings"
	"unsafe"
)

// LabelOptions is what a caller may set for a label call. The zero value
// sets nothing. The window settings are the caller's policy over a long
// text, as wtpsplit's extract and ax-k2-1's token-label packages set them
// in their own code; the header and runtime/src/pipeline/label_tokens.rs
// state the windows exactly. A pair call reads TokenLimit and
// RefuseOverLimit alone.
type LabelOptions struct {
	// TokenLimit is the longest sequence the model sees, special tokens
	// included: the window of a token-label call, the limit of a pair. 0:
	// the model's own limit.
	TokenLimit int
	// Stride runs a text over the window in windows advanced by this many
	// tokens and averages the scores where they overlap. 0: such a text is
	// shortened to the window with the flag.
	Stride int
	// LastWindowRemainder makes the last window hold the rest of the text
	// instead of being pulled back to hold a full body (wtpsplit).
	LastWindowRemainder bool
	// DropSpecialPositions leaves the template's special tokens out of the
	// ids and labels, as wtpsplit reports them; unset, they carry them, as
	// the reference library's token classifier reports them.
	DropSpecialPositions bool
	// Threshold, for a head with one score per token, is the probability
	// above which the label is 1. 0: 0.5.
	Threshold float32
	// RefuseOverLimit makes a text or pair over the token limit fail the
	// call with CodeArgument naming it; unset, it is shortened to the limit
	// and its entry says so. A token-label call with a Stride shortens
	// nothing, so there it refuses nothing.
	RefuseOverLimit bool
}

// Pair is a premise and a hypothesis for LabelPairs.
type Pair struct {
	First  string
	Second string
}

// LabelledText is one text's token labels.
type LabelledText struct {
	// IDs are the token ids the labels stand for, the template's special
	// tokens included unless the call dropped them.
	IDs []uint32
	// Labels holds one label per id, an index into the result's Names.
	Labels []int
	// Scores holds one probability per id, the one the label was decided
	// from: the softmax of the chosen label for a head with several labels,
	// the sigmoid of the one score for a head with one.
	Scores []float32
	// Shortened says whether the text was shortened to the token limit.
	Shortened bool
}

// LabelTokensResult is what LabelTokens returns: one entry per text, in the
// caller's order.
type LabelTokensResult struct {
	// Names are the label names, in id order, one per label the call
	// decides: the head's names for a head with several scores; for a head
	// with one score (sat-3l-sm) the empty string for 0 and the head's one
	// name for 1, because the model's files name the scored class alone.
	Names []string
	// Texts holds one entry per text.
	Texts []LabelledText
}

// LabelledPair is one pair's label.
type LabelledPair struct {
	// Label is the argmax of Probabilities, an index into the result's Names.
	Label int
	// Probabilities is the softmax over the head's scores, one per name.
	Probabilities []float32
	// Shortened says whether the pair was shortened to the token limit.
	Shortened bool
	// Tokens counts the tokens the pair was encoded to, special tokens
	// included.
	Tokens int
}

// LabelPairsResult is what LabelPairs returns: one entry per pair, in the
// caller's order.
type LabelPairsResult struct {
	// Names are the head's label names, in id order.
	Names []string
	// Pairs holds one entry per pair.
	Pairs []LabelledPair
}

// checkedLabelOptions refuses what the C interface refuses, before the call.
func (o *LabelOptions) checked() (C.asima_label_options, error) {
	var c C.asima_label_options
	if o == nil {
		return c, nil
	}
	if o.TokenLimit < 0 || o.Stride < 0 {
		return c, &Error{Code: CodeArgument, Message: "options.TokenLimit and options.Stride are not negative"}
	}
	if o.Threshold < 0 || o.Threshold > 1 {
		return c, &Error{Code: CodeArgument, Message: "options.Threshold lies in 0 to 1"}
	}
	c.token_limit = C.size_t(o.TokenLimit)
	c.stride = C.size_t(o.Stride)
	if o.LastWindowRemainder {
		c.last_window_remainder = 1
	}
	if o.DropSpecialPositions {
		c.drop_special_positions = 1
	}
	c.threshold = C.float(o.Threshold)
	if o.RefuseOverLimit {
		c.refuse_over_limit = 1
	}
	return c, nil
}

// labelNames reads the head's names out of a result.
func labelNames(raw *C.asima_result) []string {
	count := int(C.asima_result_label_count(raw))
	names := make([]string, count)
	for label := 0; label < count; label++ {
		names[label] = C.GoString(C.asima_result_label_name(raw, C.size_t(label)))
	}
	return names
}

// LabelTokens labels every token of texts, in the caller's order: per text
// the token ids, one label per id and one probability per id. options may
// be nil. The result is copied out of the runtime before the call returns,
// so it needs no release. A model without a token-label head returns an
// error of CodeArgument.
func (m *Model) LabelTokens(texts []string, options *LabelOptions) (*LabelTokensResult, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.handle == nil {
		return nil, errClosed
	}
	cOptions, err := options.checked()
	if err != nil {
		return nil, err
	}
	cTexts, free, err := cStrings(texts, "texts")
	if err != nil {
		return nil, err
	}
	defer free()

	var raw *C.asima_result
	var rawError *C.asima_error
	status := C.asima_label_tokens(m.handle, cTexts, C.size_t(len(texts)), &cOptions, &raw, &rawError)
	if status != C.ASIMA_OK {
		return nil, takeError(status, rawError)
	}
	defer C.asima_result_release(raw)

	count := int(C.asima_result_count(raw))
	result := &LabelTokensResult{Names: labelNames(raw), Texts: make([]LabelledText, count)}
	for index := 0; index < count; index++ {
		tokens := int(C.asima_result_tokens(raw, C.size_t(index)))
		text := LabelledText{
			IDs:       make([]uint32, tokens),
			Labels:    make([]int, tokens),
			Scores:    make([]float32, tokens),
			Shortened: C.asima_result_shortened(raw, C.size_t(index)) != 0,
		}
		if tokens > 0 {
			ids := C.asima_result_ids(raw, C.size_t(index))
			labels := C.asima_result_labels(raw, C.size_t(index))
			scores := C.asima_result_scores(raw, C.size_t(index))
			copy(text.IDs, unsafe.Slice((*uint32)(unsafe.Pointer(ids)), tokens))
			for position, label := range unsafe.Slice((*uint32)(unsafe.Pointer(labels)), tokens) {
				text.Labels[position] = int(label)
			}
			copy(text.Scores, unsafe.Slice((*float32)(unsafe.Pointer(scores)), tokens))
		}
		result.Texts[index] = text
	}
	return result, nil
}

// LabelPairs labels pairs, in the caller's order: per pair the label and the
// class probabilities. options may be nil; only its TokenLimit and
// RefuseOverLimit are read, and a pair over the limit is shortened with the
// flag or refused. The result is copied out of the runtime before the call
// returns, so it needs no release. A model without a sequence-label head
// returns an error of CodeArgument.
func (m *Model) LabelPairs(pairs []Pair, options *LabelOptions) (*LabelPairsResult, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.handle == nil {
		return nil, errClosed
	}
	cOptions, err := options.checked()
	if err != nil {
		return nil, err
	}
	for index, pair := range pairs {
		if strings.ContainsRune(pair.First, 0) || strings.ContainsRune(pair.Second, 0) {
			return nil, &Error{Code: CodeArgument, Message: fmt.Sprintf("pairs[%d] holds a NUL character", index)}
		}
	}
	cPairs := make([]C.asima_pair, len(pairs))
	for index, pair := range pairs {
		cPairs[index].first = C.CString(pair.First)
		cPairs[index].second = C.CString(pair.Second)
	}
	defer func() {
		for _, pair := range cPairs {
			C.free(unsafe.Pointer(pair.first))
			C.free(unsafe.Pointer(pair.second))
		}
	}()
	var pairsPointer *C.asima_pair
	if len(cPairs) > 0 {
		pairsPointer = &cPairs[0]
	}

	var raw *C.asima_result
	var rawError *C.asima_error
	status := C.asima_label_pairs(m.handle, pairsPointer, C.size_t(len(pairs)), &cOptions, &raw, &rawError)
	if status != C.ASIMA_OK {
		return nil, takeError(status, rawError)
	}
	defer C.asima_result_release(raw)

	count := int(C.asima_result_count(raw))
	names := labelNames(raw)
	result := &LabelPairsResult{Names: names, Pairs: make([]LabelledPair, count)}
	for index := 0; index < count; index++ {
		pair := LabelledPair{
			Probabilities: make([]float32, len(names)),
			Shortened:     C.asima_result_shortened(raw, C.size_t(index)) != 0,
			Tokens:        int(C.asima_result_tokens(raw, C.size_t(index))),
		}
		if len(names) > 0 {
			pair.Label = int(*C.asima_result_labels(raw, C.size_t(index)))
			scores := C.asima_result_scores(raw, C.size_t(index))
			copy(pair.Probabilities, unsafe.Slice((*float32)(unsafe.Pointer(scores)), len(names)))
		}
		result.Pairs[index] = pair
	}
	return result, nil
}
