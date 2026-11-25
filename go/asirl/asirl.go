// Package asirl is the Go interface of the asirl inference runtime for
// Apple Silicon Macs: a loaded encoder takes texts and returns embeddings
// (Embed), token labels (LabelTokens) or pair labels (LabelPairs), the one
// of the three its head answers, and a loaded generative model takes a
// prompt or a chat conversation and returns generated text, whole
// (Generate) or piece by piece (GenerateStream), and the most likely next
// token at every position of a sequence (Score); Kind names which.
//
// The package wraps the C interface of runtime/include/asirl.h through cgo
// and nothing else; docs/interface.md describes both. It requires no other
// Go module. The link line names the static library target/release/libasirl.a
// (`make build`), the mlx-c archives the library's MLX path runs on and the
// llama.cpp archives its llama.cpp path runs on, each from the build
// directory runtime/foreign-libraries.json names (`make mlxc`, `make
// llamacpp`), and the system frameworks and libraries the two call into, so the package
// builds from this repository as it lies; a consumer elsewhere sets
// CGO_CFLAGS and CGO_LDFLAGS to its copies of the header and the archives.
// The package is built for macOS 27.0, the minimum system, the deployment
// target of the list. A model loaded over MLX needs MLX's shader library
// mlx.metallib beside the executable, or where LoadOptions.ShaderLibrary
// names it; a model loaded over llama.cpp needs LoadOptions.CacheDir, where
// the load builds the GGUF file it runs on once and finds it afterwards
// (CacheState says which).
//
// A text over the token limit is shortened to it by default and its entry
// says so (Shortened); with RefuseOverLimit set in the options the call
// returns an error of CodeArgument naming the first entry over the limit
// instead. A model with a query instruction (multilingual-e5-base,
// snowflake-arctic-embed-m-v2.0, Qwen3-Embedding-0.6B in the model set)
// takes it as EmbedOptions.Prefix for a query and the passage prefix, or
// none, for a document; the runtime adds no prefix of its own.
//
// Every failure is an *Error carrying the Code of the C interface and the
// reason in words. A panic inside the runtime arrives as CodeInternal and
// never as a crash. A Model may be used from several goroutines at once:
// tokenisation runs outside any lock, and the GPU passes of one model run
// one after another behind the model's own lock; the same texts give the
// same bytes from sixteen goroutines as from one (asirl_test.go holds it
// to that). Close releases the GPU resources; the garbage collector does
// not, so every Load is paired with a Close.
package asirl

/*
#cgo CFLAGS: -I${SRCDIR}/../../runtime/include -mmacosx-version-min=27.0
#cgo LDFLAGS: -L${SRCDIR}/../../target/release -lasirl -lobjc -framework Foundation -framework Metal
#cgo LDFLAGS: -L${SRCDIR}/../../bench/vendor/mlx-c/build -lmlxc -lmlx -ljaccl -lgguflib
#cgo LDFLAGS: -L${SRCDIR}/../../bench/vendor/llama.cpp/install-lib/lib -lllama -lggml -lggml-base -lggml-cpu -lggml-blas -lggml-metal
#cgo LDFLAGS: -framework Accelerate -lc++
#include <stdlib.h>
#include "asirl.h"
*/
import "C"

import (
	"errors"
	"fmt"
	"strings"
	"sync"
	"unsafe"
)

// Code is the kind of failure, the integer of the C interface's
// ASIRL_ERROR_* constants (runtime/src/error.rs fixes the numbers).
type Code int32

// The codes of the C interface, by number.
const (
	// CodeIO: a file could not be read or opened.
	CodeIO Code = 1
	// CodeFormat: a file's content is not what its format requires.
	CodeFormat Code = 2
	// CodeMissing: a file lacks something the runtime needs.
	CodeMissing Code = 3
	// CodeUnsupported: a file names something the runtime does not implement.
	CodeUnsupported Code = 4
	// CodeMemory: the model needs more memory than the machine, or the
	// caller's limit, provides.
	CodeMemory Code = 5
	// CodeGPU: the GPU refused a call or failed a pass.
	CodeGPU Code = 6
	// CodeArgument: an argument the runtime cannot act on.
	CodeArgument Code = 7
	// CodeInternal: a defect of the runtime, a panic caught at the boundary.
	CodeInternal Code = 8
)

var codeNames = map[Code]string{
	CodeIO:          "io",
	CodeFormat:      "format",
	CodeMissing:     "missing",
	CodeUnsupported: "unsupported",
	CodeMemory:      "memory",
	CodeGPU:         "gpu",
	CodeArgument:    "argument",
	CodeInternal:    "internal",
}

// String names the code as runtime/src/error.rs spells its variant, in
// lower case; an unknown number is printed as such.
func (c Code) String() string {
	if name, ok := codeNames[c]; ok {
		return name
	}
	return fmt.Sprintf("code %d", int32(c))
}

// Kind is which call a model answers, the integer of the C interface's
// ASIRL_KIND_* constants.
type Kind int32

// The kinds of the C interface, by number.
const (
	// KindEmbed: an embedder, which answers Embed.
	KindEmbed Kind = 1
	// KindLabelTokens: a token classifier, which answers LabelTokens.
	KindLabelTokens Kind = 2
	// KindLabelPairs: a sequence classifier, which answers LabelPairs.
	KindLabelPairs Kind = 3
	// KindGenerate: a generative model, which answers Generate,
	// GenerateStream and Score.
	KindGenerate Kind = 4
)

var kindNames = map[Kind]string{
	KindEmbed:       "embed",
	KindLabelTokens: "label_tokens",
	KindLabelPairs:  "label_pairs",
	KindGenerate:    "generate",
}

// String names the kind as the request sets of the harness name it
// (embed, label_tokens, label_pairs, generate); an unknown number is
// printed as such.
func (k Kind) String() string {
	if name, ok := kindNames[k]; ok {
		return name
	}
	return fmt.Sprintf("kind %d", int32(k))
}

// Error is what a failing call returns: the code and the reason, with the
// file it concerns in front where one is known.
type Error struct {
	Code    Code
	Message string
}

// Error returns the reason.
func (e *Error) Error() string {
	return e.Message
}

// Is makes errors.Is(err, &Error{Code: c}) true for every error of code c.
func (e *Error) Is(target error) bool {
	var other *Error
	if !errors.As(target, &other) {
		return false
	}
	return other.Message == "" && other.Code == e.Code
}

// Version returns the library's version: the crate version, `+` and the
// build id (the first twelve characters of the git commit the library was
// built from, `.dirty` appended when its inputs differed from that commit,
// `unknown` where git could not say).
func Version() string {
	return C.GoString(C.asirl_version())
}

// Build returns the build in words: the full commit, whether the inputs
// matched it, the cargo profile, the deployment target and the CPU target.
func Build() string {
	return C.GoString(C.asirl_build())
}

// takeError turns the error object of a failed call into an *Error and
// frees it.
func takeError(status C.int32_t, raw *C.asirl_error) error {
	if raw == nil {
		return &Error{Code: Code(status), Message: "the runtime reported no reason"}
	}
	err := &Error{Code: Code(C.asirl_error_code(raw)), Message: C.GoString(C.asirl_error_message(raw))}
	C.asirl_error_free(raw)
	return err
}

// Backend is the backend a model runs over, the integer of the C
// interface's ASIRL_BACKEND_* constants.
type Backend int32

// The backends of the C interface, by number.
const (
	// BackendRouted: the runtime chooses the backend.
	BackendRouted Backend = 0
	// BackendOwn: the own Metal path.
	BackendOwn Backend = 1
	// BackendMLX: MLX through mlx-c.
	BackendMLX Backend = 2
	// BackendLlamaCpp: llama.cpp as a linked library.
	BackendLlamaCpp Backend = 3
)

var backendNames = map[Backend]string{
	BackendRouted:   "routed",
	BackendOwn:      "own",
	BackendMLX:      "mlx",
	BackendLlamaCpp: "llamacpp",
}

// String names the backend as the routing entries name it (own, mlx,
// llamacpp; routed for 0); an unknown number is printed as such.
func (b Backend) String() string {
	if name, ok := backendNames[b]; ok {
		return name
	}
	return fmt.Sprintf("backend %d", int32(b))
}

// Route is why a load took its backend, the integer of the C interface's
// ASIRL_ROUTE_* constants.
type Route int32

// The routes of the C interface, by number.
const (
	// RouteNone: no route chose the backend: a closed model. Every load is
	// routed, so a loaded model answers one of the four below.
	RouteNone Route = 0
	// RouteMember: the model is one of the set, routed by its entry for the
	// device's chip class.
	RouteMember Route = 1
	// RouteFamily: the model is outside the set, routed by its family's
	// preference order.
	RouteFamily Route = 2
	// RouteOverride: the caller named the backend in LoadOptions.Backend.
	RouteOverride Route = 3
	// RouteFile: the path names a GGUF file a caller brings, which
	// llama.cpp alone reads.
	RouteFile Route = 4
)

var routeNames = map[Route]string{
	RouteNone:     "none",
	RouteMember:   "member",
	RouteFamily:   "family",
	RouteOverride: "override",
	RouteFile:     "file",
}

// String names the route (none, member, family, override, file); an unknown
// number is printed as such.
func (r Route) String() string {
	if name, ok := routeNames[r]; ok {
		return name
	}
	return fmt.Sprintf("route %d", int32(r))
}

// ChipClass is the class of chip a load runs under, picked by the highest
// Apple GPU family of the device, the integer of the C interface's
// ASIRL_CHIP_CLASS_* constants.
type ChipClass int32

// The chip classes of the C interface, by number.
const (
	// ChipClassM2: a GPU of the Apple8 family, the M2 generation, asirl's
	// floor.
	ChipClassM2 ChipClass = 1
	// ChipClassM3: a GPU of the Apple9 family or later, the M3 generation
	// and after.
	ChipClassM3 ChipClass = 2
)

var chipClassNames = map[ChipClass]string{
	ChipClassM2: "m2",
	ChipClassM3: "m3",
}

// String names the class as records and routing entries name it (m2, m3);
// an unknown number is printed as such.
func (c ChipClass) String() string {
	if name, ok := chipClassNames[c]; ok {
		return name
	}
	return fmt.Sprintf("chip class %d", int32(c))
}

// DeviceChipClass returns the chip class of this machine. A GPU below the
// Apple8 family is below asirl's floor, the M2: the error is CodeUnsupported
// naming the chip and the floor, and every Load refuses with the same error
// before it reads a file. The answer is determined once per process.
func DeviceChipClass() (ChipClass, error) {
	var raw *C.asirl_error
	class := C.asirl_device_chip_class(&raw)
	if class == 0 {
		return 0, takeError(C.int32_t(CodeInternal), raw)
	}
	return ChipClass(class), nil
}

// LoadOptions is what a caller may set when loading. The zero value sets
// nothing.
type LoadOptions struct {
	// MemoryLimit lowers the memory the model may take below what the
	// machine provides, in bytes; the memory check before any GPU buffer
	// exists is held to it. 0: the machine's own figure.
	MemoryLimit uint64
	// Backend names the backend the model runs over in place of the routed
	// choice. A backend without model code for the model's architecture is
	// refused with CodeUnsupported naming both. BackendRouted: routed.
	Backend Backend
	// ShaderLibrary is the path of MLX's shader library mlx.metallib, read
	// by a load over MLX. A missing file is CodeMissing naming the path and
	// the option, before any GPU operation; MLX takes the location once per
	// process, so a later load naming another file is CodeArgument naming
	// both. Empty: mlx.metallib beside the executable.
	ShaderLibrary string
	// CacheDir is the cache directory, the one directory for every file the
	// runtime derives from a model's published weights (the GGUF file of a
	// load over llama.cpp), each written once, keyed by its source's hash.
	// A missing directory is CodeArgument, one that cannot be written on a
	// miss or lacks the space CodeIO, each naming the directory and the
	// reason. Empty: none, which a load whose backend needs a cached file
	// refuses with CodeArgument.
	CacheDir string
	// Weights names the weights the model runs in place of the routed ones,
	// where the backend offers them: f16 on every encoder backend. A name
	// the backend does not offer is CodeArgument naming what it offers.
	// Empty: the routed weights.
	Weights string
	// KernelVariants names the kernel variants of the own path in place of
	// the routing entry's: "m2" takes the M2 defaults for every kernel,
	// "apple9:<kernel>,<kernel>" the Apple9 macro set for the kernels named.
	// A kernel without an Apple9 set, or any Apple9 set on a device below
	// GPU family Apple9, is CodeUnsupported naming the kernel and the
	// family; another text, or the option on a load over MLX or llama.cpp,
	// is CodeArgument. Empty: the routing entry's.
	KernelVariants string
}

// CacheState is how a load used the cache directory, the integer of the C
// interface's ASIRL_CACHE_* constants.
type CacheState int32

// The cache states of the C interface, by number.
const (
	// CacheUnused: the load needed no cached file.
	CacheUnused CacheState = 0
	// CacheHit: the load found the cached file and accepted it.
	CacheHit CacheState = 1
	// CacheBuilt: the load built the cached file.
	CacheBuilt CacheState = 2
)

var cacheStateNames = map[CacheState]string{
	CacheUnused: "unused",
	CacheHit:    "hit",
	CacheBuilt:  "built",
}

// String names the state as the runner's info reports it (unused, hit,
// built); an unknown number is printed as such.
func (s CacheState) String() string {
	if name, ok := cacheStateNames[s]; ok {
		return name
	}
	return fmt.Sprintf("cache state %d", int32(s))
}

// Model is a loaded model on the default GPU.
type Model struct {
	mu     sync.RWMutex
	handle *C.asirl_model
}

// Load loads the model of the directory dir (config.json, tokenizer.json,
// the sentence-transformers files of an embedder and the weight files, as
// the publisher ships them) on the default GPU. A dir ending in .gguf names
// a GGUF file a caller brings instead, loaded over llama.cpp as it is, with
// the model's tokenizer.json and, for a generative file, its
// chat_template.jinja in the same directory. options may be nil.
func Load(dir string, options *LoadOptions) (*Model, error) {
	if strings.ContainsRune(dir, 0) {
		return nil, &Error{Code: CodeArgument, Message: "dir holds a NUL character"}
	}
	cDir := C.CString(dir)
	defer C.free(unsafe.Pointer(cDir))
	var cOptions C.asirl_load_options
	if options != nil {
		cOptions.memory_limit = C.uint64_t(options.MemoryLimit)
		cOptions.backend = C.int32_t(options.Backend)
		if options.ShaderLibrary != "" {
			if strings.ContainsRune(options.ShaderLibrary, 0) {
				return nil, &Error{Code: CodeArgument, Message: "ShaderLibrary holds a NUL character"}
			}
			cShaderLibrary := C.CString(options.ShaderLibrary)
			defer C.free(unsafe.Pointer(cShaderLibrary))
			cOptions.shader_library = cShaderLibrary
		}
		if options.CacheDir != "" {
			if strings.ContainsRune(options.CacheDir, 0) {
				return nil, &Error{Code: CodeArgument, Message: "CacheDir holds a NUL character"}
			}
			cCacheDir := C.CString(options.CacheDir)
			defer C.free(unsafe.Pointer(cCacheDir))
			cOptions.cache_dir = cCacheDir
		}
		if options.Weights != "" {
			if strings.ContainsRune(options.Weights, 0) {
				return nil, &Error{Code: CodeArgument, Message: "Weights holds a NUL character"}
			}
			cWeights := C.CString(options.Weights)
			defer C.free(unsafe.Pointer(cWeights))
			cOptions.weights = cWeights
		}
		if options.KernelVariants != "" {
			if strings.ContainsRune(options.KernelVariants, 0) {
				return nil, &Error{Code: CodeArgument, Message: "KernelVariants holds a NUL character"}
			}
			cKernelVariants := C.CString(options.KernelVariants)
			defer C.free(unsafe.Pointer(cKernelVariants))
			cOptions.kernel_variants = cKernelVariants
		}
	}
	var handle *C.asirl_model
	var raw *C.asirl_error
	status := C.asirl_model_load(cDir, &cOptions, &handle, &raw)
	if status != C.ASIRL_OK {
		return nil, takeError(status, raw)
	}
	return &Model{handle: handle}, nil
}

// Close releases the model and every GPU resource it holds. It waits for
// calls in flight, and a second Close does nothing. Calls after Close
// return an error of CodeArgument.
func (m *Model) Close() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.handle != nil {
		C.asirl_model_release(m.handle)
		m.handle = nil
	}
	return nil
}

// errClosed is the error of a call on a closed model.
var errClosed = &Error{Code: CodeArgument, Message: "the model is closed"}

// Kind returns which call the model answers, 0 after Close.
func (m *Model) Kind() Kind {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.handle == nil {
		return 0
	}
	return Kind(C.asirl_model_kind(m.handle))
}

// Dimension returns the width of an uncut embedding, 0 after Close.
func (m *Model) Dimension() int {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.handle == nil {
		return 0
	}
	return int(C.asirl_model_dimension(m.handle))
}

// TokenLimit returns the token limit a text is shortened to unless the
// caller sets one, 0 after Close.
func (m *Model) TokenLimit() int {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.handle == nil {
		return 0
	}
	return int(C.asirl_model_token_limit(m.handle))
}

// LoadSeconds returns the seconds the load took, files to bound path, 0
// after Close.
func (m *Model) LoadSeconds() float64 {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.handle == nil {
		return 0
	}
	return float64(C.asirl_model_load_seconds(m.handle))
}

// ChipClass returns the chip class the load ran under, 0 after Close.
func (m *Model) ChipClass() ChipClass {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.handle == nil {
		return 0
	}
	return ChipClass(C.asirl_model_chip_class(m.handle))
}

// Backend returns the backend the load took and why; 0 and RouteNone after
// Close.
func (m *Model) Backend() (Backend, Route) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.handle == nil {
		return 0, RouteNone
	}
	var reason C.int32_t
	backend := C.asirl_model_backend(m.handle, &reason)
	return Backend(backend), Route(reason)
}

// Weights returns the weights the model runs, f16 on every encoder
// backend; "" after Close.
func (m *Model) Weights() string {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.handle == nil {
		return ""
	}
	return C.GoString(C.asirl_model_weights(m.handle))
}

// KernelVariants returns the kernel variants the model's forward
// dispatches, "<kernel>=<m2|apple9>,..." sorted by kernel, as in
// "attention=m2,embed=m2,linear=apple9,norm=m2,pool=m2"; "" on the MLX and
// llama.cpp paths and after Close.
func (m *Model) KernelVariants() string {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.handle == nil {
		return ""
	}
	return C.GoString(C.asirl_model_kernel_variants(m.handle))
}

// BackendLimits returns the limits the model's backend applied at load:
// MLX's memory limit and its cache limit in bytes, and true, on the MLX
// path; zeros and false on a path that sets none, and after Close.
func (m *Model) BackendLimits() (memoryLimit, cacheLimit uint64, set bool) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.handle == nil {
		return 0, 0, false
	}
	var memory, cache C.uint64_t
	if C.asirl_model_backend_limits(m.handle, &memory, &cache) == 0 {
		return 0, 0, false
	}
	return uint64(memory), uint64(cache), true
}

// CacheState returns how the load used the cache directory: CacheHit or
// CacheBuilt on a backend that runs from a cached file, CacheUnused on the
// others and after Close.
func (m *Model) CacheState() CacheState {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.handle == nil {
		return CacheUnused
	}
	return CacheState(C.asirl_model_cache_state(m.handle))
}

// CacheBuildSeconds returns the seconds the load spent building the cached
// file, part of LoadSeconds; 0 where it built nothing and after Close.
func (m *Model) CacheBuildSeconds() float64 {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.handle == nil {
		return 0
	}
	return float64(C.asirl_model_cache_build_seconds(m.handle))
}

// EmbedOptions is what a caller may set for an embedding call. The zero
// value sets nothing.
type EmbedOptions struct {
	// Prefix is put in front of every text before tokenisation: the query
	// instruction or the passage prefix the model publishes for the text's
	// role. The caller applies the prefix its role prescribes; the runtime
	// adds none of its own.
	Prefix string
	// Dimensions keeps the first n values of every vector, scaled to unit
	// length again. 0: the whole vector.
	Dimensions int
	// TokenLimit holds every text to this many tokens, special tokens
	// included. 0: the model's own limit.
	TokenLimit int
	// RefuseOverLimit makes a text over the token limit fail the call with
	// CodeArgument naming it; unset, the text is shortened to the limit and
	// its Embedding says so.
	RefuseOverLimit bool
}

// Embedding is one text's embedding.
type Embedding struct {
	// Vector has Dimension values, unit length where the model normalises.
	Vector []float32
	// Shortened says whether the text was shortened to the token limit.
	Shortened bool
	// Tokens counts the tokens the text was embedded from, special tokens
	// included.
	Tokens int
}

// EmbedResult is what Embed returns: one embedding per text, in the
// caller's order.
type EmbedResult struct {
	// Dimension is the length of every vector.
	Dimension int
	// Embeddings holds one entry per text.
	Embeddings []Embedding
}

// cStrings is texts as an array of C strings, with the function that frees
// them; a text holding a NUL character is refused with CodeArgument, because
// the C interface takes NUL-terminated strings. The pointer is nil for no
// texts.
func cStrings(texts []string, what string) (**C.char, func(), error) {
	for index, text := range texts {
		if strings.ContainsRune(text, 0) {
			return nil, nil, &Error{Code: CodeArgument, Message: fmt.Sprintf("%s[%d] holds a NUL character", what, index)}
		}
	}
	cTexts := make([]*C.char, len(texts))
	for index, text := range texts {
		cTexts[index] = C.CString(text)
	}
	free := func() {
		for _, cText := range cTexts {
			C.free(unsafe.Pointer(cText))
		}
	}
	var pointer **C.char
	if len(cTexts) > 0 {
		pointer = &cTexts[0]
	}
	return pointer, free, nil
}

// Embed embeds texts, one vector each, in the caller's order. options may be
// nil. The result is copied out of the runtime before the call returns, so
// it needs no release. A model with a label head returns an error of
// CodeArgument.
func (m *Model) Embed(texts []string, options *EmbedOptions) (*EmbedResult, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.handle == nil {
		return nil, errClosed
	}
	if options != nil && strings.ContainsRune(options.Prefix, 0) {
		return nil, &Error{Code: CodeArgument, Message: "options.Prefix holds a NUL character"}
	}
	if options != nil && (options.Dimensions < 0 || options.TokenLimit < 0) {
		return nil, &Error{Code: CodeArgument, Message: "options.Dimensions and options.TokenLimit are not negative"}
	}
	textsPointer, free, err := cStrings(texts, "texts")
	if err != nil {
		return nil, err
	}
	defer free()

	var cOptions C.asirl_embed_options
	if options != nil {
		if options.Prefix != "" {
			cOptions.prefix = C.CString(options.Prefix)
			defer C.free(unsafe.Pointer(cOptions.prefix))
		}
		cOptions.dimensions = C.size_t(options.Dimensions)
		cOptions.token_limit = C.size_t(options.TokenLimit)
		if options.RefuseOverLimit {
			cOptions.refuse_over_limit = 1
		}
	}

	var raw *C.asirl_result
	var rawError *C.asirl_error
	status := C.asirl_embed(m.handle, textsPointer, C.size_t(len(texts)), &cOptions, &raw, &rawError)
	if status != C.ASIRL_OK {
		return nil, takeError(status, rawError)
	}
	defer C.asirl_result_release(raw)

	count := int(C.asirl_result_count(raw))
	dimension := int(C.asirl_result_dimension(raw))
	result := &EmbedResult{Dimension: dimension, Embeddings: make([]Embedding, count)}
	for index := 0; index < count; index++ {
		vector := make([]float32, dimension)
		if dimension > 0 {
			row := C.asirl_result_vector(raw, C.size_t(index))
			copy(vector, unsafe.Slice((*float32)(unsafe.Pointer(row)), dimension))
		}
		result.Embeddings[index] = Embedding{
			Vector:    vector,
			Shortened: C.asirl_result_shortened(raw, C.size_t(index)) != 0,
			Tokens:    int(C.asirl_result_tokens(raw, C.size_t(index))),
		}
	}
	return result, nil
}
