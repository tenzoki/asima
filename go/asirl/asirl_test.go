package asirl

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

// The models the tests load when ASIRL_MODELS names the models directory,
// under their manifest directory names: the first embedder of the plan, the
// sentence-boundary model and the zero-shot classifier of step 37. The walk
// over every encoder model (step 42) reads the list from the Makefile.
const (
	testModel      = "all-MiniLM-L6-v2"
	testTokenModel = "sat-3l-sm"
	testPairModel  = "bge-m3-zeroshot-v2.0-c"
)

func TestVersionNamesTheCrateAndTheBuild(t *testing.T) {
	version := Version()
	if !strings.Contains(version, "+") {
		t.Fatalf("Version() = %q, want <crate>+<build id>", version)
	}
	if !strings.HasPrefix(Build(), "commit ") {
		t.Fatalf("Build() = %q, want it to start with the commit", Build())
	}
}

func TestTheDeviceChipClassIsAClassAndAClosedModelHasNone(t *testing.T) {
	class, err := DeviceChipClass()
	if err != nil {
		t.Fatalf("DeviceChipClass: %v", err)
	}
	if class != ChipClassM2 && class != ChipClassM3 {
		t.Fatalf("DeviceChipClass = %v, want m2 or m3", class)
	}
	t.Logf("chip class %v", class)
	if ChipClassM2.String() != "m2" || ChipClassM3.String() != "m3" || ChipClass(7).String() != "chip class 7" {
		t.Fatalf("ChipClass.String: %q %q %q", ChipClassM2.String(), ChipClassM3.String(), ChipClass(7).String())
	}
	if (&Model{}).ChipClass() != 0 {
		t.Fatal("a model without a handle has a chip class")
	}
}

func TestTheBackendsAndRoutesCarryTheirNamesAndAClosedModelHasNone(t *testing.T) {
	if BackendOwn.String() != "own" || BackendMLX.String() != "mlx" || BackendLlamaCpp.String() != "llamacpp" || BackendRouted.String() != "routed" || Backend(9).String() != "backend 9" {
		t.Fatalf("Backend.String: %q %q %q %q %q", BackendOwn.String(), BackendMLX.String(), BackendLlamaCpp.String(), BackendRouted.String(), Backend(9).String())
	}
	if RouteNone.String() != "none" || RouteMember.String() != "member" || RouteFamily.String() != "family" || RouteOverride.String() != "override" || RouteFile.String() != "file" || Route(9).String() != "route 9" {
		t.Fatalf("Route.String: %q %q %q %q %q", RouteNone.String(), RouteMember.String(), RouteFamily.String(), RouteOverride.String(), Route(9).String())
	}
	if (&Model{}).KernelVariants() != "" {
		t.Fatalf("a closed model reports the kernel variants %q", (&Model{}).KernelVariants())
	}
	if backend, route := (&Model{}).Backend(); backend != 0 || route != RouteNone || (&Model{}).Weights() != "" {
		t.Fatalf("a closed model took %v by %v and runs %q", backend, route, (&Model{}).Weights())
	}
}

func TestTheCacheStatesCarryTheirNamesAndAClosedModelUsedNone(t *testing.T) {
	if CacheUnused.String() != "unused" || CacheHit.String() != "hit" || CacheBuilt.String() != "built" || CacheState(7).String() != "cache state 7" {
		t.Fatalf("CacheState.String: %q %q %q %q", CacheUnused.String(), CacheHit.String(), CacheBuilt.String(), CacheState(7).String())
	}
	if (&Model{}).CacheState() != CacheUnused || (&Model{}).CacheBuildSeconds() != 0 {
		t.Fatal("a model without a handle reports a cache state or a build")
	}
}

func TestAMissingDirectoryGivesACodeAndAMessage(t *testing.T) {
	model, err := Load(filepath.Join(t.TempDir(), "nowhere"), nil)
	if model != nil {
		t.Fatal("a model for a missing directory")
	}
	var failure *Error
	if !errors.As(err, &failure) {
		t.Fatalf("err = %T %v, want *Error", err, err)
	}
	if failure.Code != CodeIO {
		t.Fatalf("code = %v, want %v", failure.Code, CodeIO)
	}
	if !strings.Contains(failure.Message, "config.json") {
		t.Fatalf("message = %q, want it to name config.json", failure.Message)
	}
	if !errors.Is(err, &Error{Code: CodeIO}) {
		t.Fatal("errors.Is does not match the code")
	}
	if errors.Is(err, &Error{Code: CodeGPU}) {
		t.Fatal("errors.Is matches another code")
	}
	if CodeIO.String() != "io" || Code(99).String() != "code 99" {
		t.Fatalf("Code.String: %q %q", CodeIO.String(), Code(99).String())
	}
	if _, err := Load("a\x00b", nil); !errors.Is(err, &Error{Code: CodeArgument}) {
		t.Fatalf("a NUL in dir: %v", err)
	}
}

func TestACallOnAClosedModelIsAnError(t *testing.T) {
	model := &Model{}
	if err := model.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := model.Embed([]string{"a"}, nil); !errors.Is(err, &Error{Code: CodeArgument}) {
		t.Fatalf("Embed after Close: %v", err)
	}
	if _, err := model.LabelTokens([]string{"a"}, nil); !errors.Is(err, &Error{Code: CodeArgument}) {
		t.Fatalf("LabelTokens after Close: %v", err)
	}
	if _, err := model.LabelPairs([]Pair{{"a", "b"}}, nil); !errors.Is(err, &Error{Code: CodeArgument}) {
		t.Fatalf("LabelPairs after Close: %v", err)
	}
	if model.Dimension() != 0 || model.TokenLimit() != 0 || model.LoadSeconds() != 0 || model.Kind() != 0 {
		t.Fatal("a closed model reports figures")
	}
	if KindEmbed.String() != "embed" || KindLabelPairs.String() != "label_pairs" || Kind(9).String() != "kind 9" {
		t.Fatalf("Kind.String: %q %q %q", KindEmbed, KindLabelPairs, Kind(9))
	}
}

// writeConfig makes a scratch model directory under the test's temporary
// directory, never under models/, holding one config.json of text.
func writeConfig(t *testing.T, name, text string) string {
	t.Helper()
	dir := filepath.Join(t.TempDir(), name)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

// loadFailure loads dir, which must fail, and returns the error.
func loadFailure(t *testing.T, dir string, options *LoadOptions) *Error {
	t.Helper()
	model, err := Load(dir, options)
	if model != nil {
		_ = model.Close()
		t.Fatalf("Load(%s) gave a model", dir)
	}
	var failure *Error
	if !errors.As(err, &failure) {
		t.Fatalf("Load(%s): err = %T %v, want *Error", dir, err, err)
	}
	return failure
}

func TestADamagedAnIncompleteAndAnUnsupportedConfigEachGiveTheirCode(t *testing.T) {
	// Damaged: the file is not JSON.
	failure := loadFailure(t, writeConfig(t, "damaged", `{"model_type": "bert",`), nil)
	if failure.Code != CodeFormat || !strings.Contains(failure.Message, "config.json") {
		t.Fatalf("damaged: %v %q", failure.Code, failure.Message)
	}
	// Incomplete: well-formed JSON that lacks what the runtime needs.
	failure = loadFailure(t, writeConfig(t, "incomplete", `{"model_type": "bert", "architectures": ["BertModel"]}`), nil)
	if failure.Code != CodeMissing || !strings.Contains(failure.Message, "config.json") {
		t.Fatalf("incomplete: %v %q", failure.Code, failure.Message)
	}
	// Unsupported: an architecture the runtime has no path for.
	failure = loadFailure(t, writeConfig(t, "unsupported", `{"model_type": "gpt2", "architectures": ["GPT2Model"]}`), nil)
	if failure.Code != CodeUnsupported || !strings.Contains(failure.Message, "gpt2") {
		t.Fatalf("unsupported: %v %q", failure.Code, failure.Message)
	}
}

func TestAMemoryLimitTheModelDoesNotFitIsRefusedWithTheMemoryCode(t *testing.T) {
	root := os.Getenv("ASIRL_MODELS")
	if root == "" {
		t.Skip("ASIRL_MODELS does not name the models directory")
	}
	dir := filepath.Join(root, testModel)
	if _, err := os.Stat(filepath.Join(dir, "config.json")); err != nil {
		t.Skipf("%s is not fetched: %v", dir, err)
	}
	failure := loadFailure(t, dir, &LoadOptions{MemoryLimit: 1})
	if failure.Code != CodeMemory || !strings.Contains(failure.Message, "limited by the caller to") {
		t.Fatalf("memory: %v %q", failure.Code, failure.Message)
	}
	t.Logf("memory: %s", failure.Message)
}

func TestATextOverTheLimitIsShortenedByDefaultAndRefusedOnRequest(t *testing.T) {
	long := strings.Repeat("A sentence over the limit, which goes on and on. ", 4)
	refused := func(t *testing.T, err error, entry string, limit int) {
		t.Helper()
		var failure *Error
		if !errors.As(err, &failure) || failure.Code != CodeArgument {
			t.Fatalf("refused: %v", err)
		}
		if !strings.HasPrefix(failure.Message, entry+" has ") || !strings.Contains(failure.Message, fmt.Sprintf("over the limit of %d", limit)) {
			t.Fatalf("refused: %q", failure.Message)
		}
		t.Logf("refused: %s", failure.Message)
	}

	t.Run("embed", func(t *testing.T) {
		model := loadNamedModel(t, testModel)
		result, err := model.Embed([]string{long, "short"}, &EmbedOptions{TokenLimit: 6})
		if err != nil {
			t.Fatal(err)
		}
		if !result.Embeddings[0].Shortened || result.Embeddings[0].Tokens != 6 || result.Embeddings[1].Shortened {
			t.Fatalf("shortened by default: %+v", result.Embeddings)
		}
		_, err = model.Embed([]string{"short", long}, &EmbedOptions{TokenLimit: 6, RefuseOverLimit: true})
		refused(t, err, "texts[1]", 6)
		if _, err := model.Embed([]string{"short"}, &EmbedOptions{TokenLimit: 6, RefuseOverLimit: true}); err != nil {
			t.Fatalf("within the limit: %v", err)
		}
	})
	t.Run("label_tokens", func(t *testing.T) {
		model := loadNamedModel(t, testTokenModel)
		result, err := model.LabelTokens([]string{long}, &LabelOptions{TokenLimit: 8})
		if err != nil {
			t.Fatal(err)
		}
		if !result.Texts[0].Shortened || len(result.Texts[0].IDs) != 8 {
			t.Fatalf("shortened by default: %+v", result.Texts[0])
		}
		_, err = model.LabelTokens([]string{long}, &LabelOptions{TokenLimit: 8, RefuseOverLimit: true})
		refused(t, err, "texts[0]", 8)
		// With a stride the text runs in windows and nothing is refused.
		whole, err := model.LabelTokens([]string{long}, &LabelOptions{TokenLimit: 8, Stride: 3, RefuseOverLimit: true})
		if err != nil || whole.Texts[0].Shortened || len(whole.Texts[0].IDs) <= 8 {
			t.Fatalf("windows: %v %+v", err, whole)
		}
	})
	t.Run("label_pairs", func(t *testing.T) {
		model := loadNamedModel(t, testPairModel)
		result, err := model.LabelPairs([]Pair{{long, "short"}}, &LabelOptions{TokenLimit: 8})
		if err != nil {
			t.Fatal(err)
		}
		if !result.Pairs[0].Shortened || result.Pairs[0].Tokens != 8 {
			t.Fatalf("shortened by default: %+v", result.Pairs[0])
		}
		_, err = model.LabelPairs([]Pair{{"short", "short"}, {long, "short"}}, &LabelOptions{TokenLimit: 8, RefuseOverLimit: true})
		refused(t, err, "pairs[1]", 8)
	})
}

// encoderModels reads CLOSENESS_ENCODERS of the Makefile, the list of the
// encoder models brought up so far, so that the list is spelled once.
func encoderModels(t *testing.T) []string {
	t.Helper()
	text, err := os.ReadFile(filepath.Join("..", "..", "Makefile"))
	if err != nil {
		t.Fatal(err)
	}
	for _, line := range strings.Split(string(text), "\n") {
		if rest, ok := strings.CutPrefix(line, "CLOSENESS_ENCODERS ="); ok {
			models := strings.Fields(rest)
			if len(models) == 0 {
				t.Fatal("CLOSENESS_ENCODERS names no model")
			}
			return models
		}
	}
	t.Fatal("the Makefile holds no CLOSENESS_ENCODERS line")
	return nil
}

func TestEveryEncoderModelOfTheSetLoadsAndAnswersItsCall(t *testing.T) {
	root := os.Getenv("ASIRL_MODELS")
	if root == "" {
		t.Skip("ASIRL_MODELS does not name the models directory")
	}
	texts := []string{"The Commission shall adopt implementing acts laying down the rules.", "Ein kurzer Satz. Und noch einer, der weitergeht.", ""}
	pairs := []Pair{
		{"The Commission shall adopt implementing acts.", "This sentence imposes an obligation."},
		{"The weather was mild.", "This sentence describes a cybersecurity incident."},
	}
	for _, name := range encoderModels(t) {
		t.Run(name, func(t *testing.T) {
			dir := filepath.Join(root, name)
			if _, err := os.Stat(filepath.Join(dir, "config.json")); err != nil {
				t.Skipf("%s is not fetched: %v", dir, err)
			}
			model, err := Load(dir, routedOptions(t))
			if err != nil {
				t.Fatalf("Load(%s): %v", dir, err)
			}
			defer model.Close()
			if model.Dimension() <= 0 || model.TokenLimit() <= 0 {
				t.Fatalf("dimension %d, token limit %d", model.Dimension(), model.TokenLimit())
			}
			if device, err := DeviceChipClass(); err != nil || model.ChipClass() != device {
				t.Fatalf("the load ran under chip class %v, the device answers %v (%v)", model.ChipClass(), device, err)
			}
			// Routed: the entry of the device's chip class (layer plan step 14).
			if backend, route := model.Backend(); backend.String() != routedBackend(t, name, dir, model.ChipClass()) || route != RouteMember || model.Weights() != "f16" {
				t.Fatalf("the load took %v by %v and runs %q", backend, route, model.Weights())
			}
			// The kernel variants: on the own path one entry per kernel the
			// forward dispatches, attention, embed, linear and norm among
			// them; "" on MLX and llama.cpp (plan step 32, 261116-2028).
			if backend, _ := model.Backend(); backend.String() == "own" {
				if variants := model.KernelVariants(); !strings.Contains(variants, "attention=") || !strings.Contains(variants, "linear=") {
					t.Fatalf("the own path reports the kernel variants %q", variants)
				}
			} else if variants := model.KernelVariants(); variants != "" {
				t.Fatalf("the %v path reports the kernel variants %q", backend, variants)
			}
			switch kind := model.Kind(); kind {
			case KindEmbed:
				result, err := model.Embed(texts, nil)
				if err != nil {
					t.Fatal(err)
				}
				if result.Dimension != model.Dimension() || len(result.Embeddings) != len(texts) {
					t.Fatalf("dimension %d, %d embeddings", result.Dimension, len(result.Embeddings))
				}
				for index, embedding := range result.Embeddings {
					if len(embedding.Vector) != result.Dimension || embedding.Shortened || embedding.Tokens < 1 {
						t.Fatalf("texts[%d]: %d values, shortened %v, tokens %d", index, len(embedding.Vector), embedding.Shortened, embedding.Tokens)
					}
				}
				t.Logf("embed, %d dimensions, token limit %d", result.Dimension, model.TokenLimit())
			case KindLabelTokens:
				result, err := model.LabelTokens(texts, nil)
				if err != nil {
					t.Fatal(err)
				}
				if len(result.Names) == 0 || len(result.Texts) != len(texts) {
					t.Fatalf("%d names, %d texts", len(result.Names), len(result.Texts))
				}
				for index, text := range result.Texts {
					if len(text.IDs) < 2 || len(text.IDs) != len(text.Labels) || len(text.IDs) != len(text.Scores) || text.Shortened {
						t.Fatalf("texts[%d]: ids %d, labels %d, scores %d, shortened %v", index, len(text.IDs), len(text.Labels), len(text.Scores), text.Shortened)
					}
				}
				t.Logf("label_tokens, %d labels, token limit %d", len(result.Names), model.TokenLimit())
			case KindLabelPairs:
				result, err := model.LabelPairs(pairs, nil)
				if err != nil {
					t.Fatal(err)
				}
				if len(result.Names) < 2 || len(result.Pairs) != len(pairs) {
					t.Fatalf("%d names, %d pairs", len(result.Names), len(result.Pairs))
				}
				for index, pair := range result.Pairs {
					var sum float64
					for _, probability := range pair.Probabilities {
						sum += float64(probability)
					}
					if len(pair.Probabilities) != len(result.Names) || pair.Label >= len(result.Names) || math.Abs(sum-1) > 1e-3 || pair.Shortened {
						t.Fatalf("pairs[%d]: %+v", index, pair)
					}
				}
				t.Logf("label_pairs, %d labels, token limit %d", len(result.Names), model.TokenLimit())
			default:
				t.Fatalf("Kind() = %v", kind)
			}
		})
	}
}

func TestSixteenGoroutinesOnOneModelGiveTheSequentialBytes(t *testing.T) {
	model := loadTestModel(t)
	texts := make([]string, 24)
	for index := range texts {
		texts[index] = fmt.Sprintf("Text number %d of the concurrency test, which says %d words.", index, index%7+3)
	}
	sequential, err := model.Embed(texts, nil)
	if err != nil {
		t.Fatal(err)
	}
	// Each goroutine takes the texts from its own start, so the calls differ
	// in packing while every vector has a sequential counterpart; the bytes
	// must agree, as the header's thread rules promise.
	var wg sync.WaitGroup
	failures := make(chan string, 16)
	for goroutine := 0; goroutine < 16; goroutine++ {
		wg.Add(1)
		go func(goroutine int) {
			defer wg.Done()
			start := goroutine % len(texts)
			rotated := append(append([]string{}, texts[start:]...), texts[:start]...)
			result, err := model.Embed(rotated, nil)
			if err != nil {
				failures <- fmt.Sprintf("goroutine %d: %v", goroutine, err)
				return
			}
			for position := range rotated {
				original := (start + position) % len(texts)
				got, want := result.Embeddings[position].Vector, sequential.Embeddings[original].Vector
				for i := range want {
					if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
						failures <- fmt.Sprintf("goroutine %d: text %d differs from the sequential bytes at %d", goroutine, original, i)
						return
					}
				}
			}
		}(goroutine)
	}
	wg.Wait()
	close(failures)
	for failure := range failures {
		t.Error(failure)
	}
}

func TestLabelOptionsAreCheckedBeforeTheCall(t *testing.T) {
	// A live handle is not needed: the checks run before the C call, and a
	// closed model fails first only when the options pass.
	for _, options := range []LabelOptions{{Stride: -1}, {TokenLimit: -1}, {Threshold: 1.5}, {Threshold: -0.1}} {
		if _, err := options.checked(); !errors.Is(err, &Error{Code: CodeArgument}) {
			t.Fatalf("%+v: %v", options, err)
		}
	}
	if _, err := (&LabelOptions{Stride: 256, Threshold: 0.25, DropSpecialPositions: true}).checked(); err != nil {
		t.Fatal(err)
	}
	var none *LabelOptions
	if _, err := none.checked(); err != nil {
		t.Fatal(err)
	}
}

func loadNamedModel(t *testing.T, name string) *Model {
	t.Helper()
	root := os.Getenv("ASIRL_MODELS")
	if root == "" {
		t.Skip("ASIRL_MODELS does not name the models directory")
	}
	dir := filepath.Join(root, name)
	if _, err := os.Stat(filepath.Join(dir, "config.json")); err != nil {
		t.Skipf("%s is not fetched: %v", dir, err)
	}
	model, err := Load(dir, routedOptions(t))
	if err != nil {
		t.Fatalf("Load(%s): %v", dir, err)
	}
	t.Cleanup(func() { _ = model.Close() })
	return model
}

// routedOptions are the options of a routed load from the test binary,
// which go test builds outside the tree: the shader library of make mlxc
// for a model the router sends to MLX, since none lies beside the binary,
// and the cache directory build/asirl-cache/ for one it sends to llama.cpp.
// The backend is left to the router (layer plan step 14).
func routedOptions(t *testing.T) *LoadOptions {
	t.Helper()
	root, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	cacheDir := filepath.Join(root, "build", "asirl-cache")
	if err := os.MkdirAll(cacheDir, 0o755); err != nil {
		t.Fatal(err)
	}
	return &LoadOptions{ShaderLibrary: filepath.Join(root, "bench", "vendor", "mlx-c", "build", "mlx.metallib"), CacheDir: cacheDir}
}

// routedBackend is the backend the embedded routing table names for the
// model in dir on chip class class: its entry, found by the SHA-256 of its
// config.json in runtime/routing.json, which make routing-check holds to
// bench/models.toml. The entry must name the model by name.
func routedBackend(t *testing.T, name, dir string, class ChipClass) string {
	t.Helper()
	text, err := os.ReadFile(filepath.Join("..", "..", "runtime", "routing.json"))
	if err != nil {
		t.Fatal(err)
	}
	var table struct {
		Classes map[string]struct {
			Members map[string]struct {
				Name    string `json:"name"`
				Backend string `json:"backend"`
			} `json:"members"`
		} `json:"classes"`
	}
	if err := json.Unmarshal(text, &table); err != nil {
		t.Fatal(err)
	}
	config, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	digest := sha256.Sum256(config)
	member, ok := table.Classes[class.String()].Members[hex.EncodeToString(digest[:])]
	if !ok || member.Name != name {
		t.Fatalf("%s: no member of chip class %v under its config.json's hash (found %q)", name, class, member.Name)
	}
	return member.Backend
}

func loadTestModel(t *testing.T) *Model {
	t.Helper()
	return loadNamedModel(t, testModel)
}

func TestLabellingTokens(t *testing.T) {
	model := loadNamedModel(t, testTokenModel)
	if model.Dimension() != 768 || model.TokenLimit() != 512 || model.Kind() != KindLabelTokens {
		t.Fatalf("dimension %d, token limit %d, kind %v; want 768, 512 and label_tokens", model.Dimension(), model.TokenLimit(), model.Kind())
	}
	texts := []string{"Das ist ein Satz. Und noch einer, der weitergeht. Ein dritter folgt", ""}
	options := &LabelOptions{Stride: 256, DropSpecialPositions: true, Threshold: 0.25}
	result, err := model.LabelTokens(texts, options)
	if err != nil {
		t.Fatal(err)
	}
	// A head with one score decides 0 or 1: the file's one name is label 1's.
	if len(result.Names) != 2 || result.Names[0] != "" || result.Names[1] != "LABEL_0" {
		t.Fatalf("names %q, want the two labels of sat-3l-sm", result.Names)
	}
	if len(result.Texts) != len(texts) {
		t.Fatalf("%d texts", len(result.Texts))
	}
	first := result.Texts[0]
	if len(first.IDs) == 0 || len(first.IDs) != len(first.Labels) || len(first.IDs) != len(first.Scores) {
		t.Fatalf("ids %d, labels %d, scores %d", len(first.IDs), len(first.Labels), len(first.Scores))
	}
	if first.IDs[0] == 0 || first.IDs[len(first.IDs)-1] == 2 {
		t.Fatalf("the special tokens were not dropped: %v", first.IDs)
	}
	boundaries := 0
	for position, label := range first.Labels {
		if label != 0 && label != 1 {
			t.Fatalf("label %d at %d", label, position)
		}
		if (first.Scores[position] > 0.25) != (label == 1) {
			t.Fatalf("label %d with a score of %f at %d", label, first.Scores[position], position)
		}
		boundaries += label
	}
	if boundaries == 0 {
		t.Fatal("no sentence boundary in three sentences")
	}
	if first.Shortened {
		t.Fatal("a short text was shortened")
	}
	// The empty text has no tokens once the special positions are dropped.
	if len(result.Texts[1].IDs) != 0 {
		t.Fatalf("the empty text has %d ids", len(result.Texts[1].IDs))
	}

	// With the special positions kept, the ids carry <s> and </s>.
	kept, err := model.LabelTokens(texts[:1], &LabelOptions{Threshold: 0.25})
	if err != nil {
		t.Fatal(err)
	}
	ids := kept.Texts[0].IDs
	if len(ids) != len(first.IDs)+2 || ids[0] != 0 || ids[len(ids)-1] != 2 {
		t.Fatalf("the special positions are not kept: %v", ids)
	}

	// A text over the window: shortened without a stride, whole with one.
	long := strings.Repeat("Ein Satz über das Fenster hinaus. ", 120)
	shortened, err := model.LabelTokens([]string{long}, &LabelOptions{TokenLimit: 64})
	if err != nil {
		t.Fatal(err)
	}
	if !shortened.Texts[0].Shortened || len(shortened.Texts[0].IDs) != 64 {
		t.Fatalf("a limit of 64: shortened %v, %d ids", shortened.Texts[0].Shortened, len(shortened.Texts[0].IDs))
	}
	whole, err := model.LabelTokens([]string{long}, &LabelOptions{TokenLimit: 64, Stride: 32, DropSpecialPositions: true})
	if err != nil {
		t.Fatal(err)
	}
	if whole.Texts[0].Shortened || len(whole.Texts[0].IDs) <= 62 {
		t.Fatalf("windows: shortened %v, %d ids", whole.Texts[0].Shortened, len(whole.Texts[0].IDs))
	}

	// No texts: no entries and no error; the wrong call: an argument error.
	empty, err := model.LabelTokens(nil, nil)
	if err != nil || len(empty.Texts) != 0 || len(empty.Names) != 2 {
		t.Fatalf("no texts: %v %+v", err, empty)
	}
	if _, err := model.Embed(texts[:1], nil); !errors.Is(err, &Error{Code: CodeArgument}) {
		t.Fatalf("Embed on a token classifier: %v", err)
	}
	if _, err := model.LabelPairs([]Pair{{"a", "b"}}, nil); !errors.Is(err, &Error{Code: CodeArgument}) {
		t.Fatalf("LabelPairs on a token classifier: %v", err)
	}
	if _, err := model.LabelTokens(texts[:1], &LabelOptions{Stride: 1000}); !errors.Is(err, &Error{Code: CodeArgument}) {
		t.Fatalf("a stride over the window: %v", err)
	}
}

func TestLabellingPairs(t *testing.T) {
	model := loadNamedModel(t, testPairModel)
	if model.Dimension() != 1024 || model.Kind() != KindLabelPairs {
		t.Fatalf("dimension %d, kind %v; want 1024 and label_pairs", model.Dimension(), model.Kind())
	}
	pairs := []Pair{
		{"The Commission shall adopt implementing acts.", "This sentence imposes an obligation."},
		{"The weather was mild.", "This sentence describes a cybersecurity incident."},
	}
	result, err := model.LabelPairs(pairs, &LabelOptions{TokenLimit: 512})
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Names) != 2 || result.Names[0] != "entailment" || result.Names[1] != "not_entailment" {
		t.Fatalf("names %v", result.Names)
	}
	if len(result.Pairs) != len(pairs) {
		t.Fatalf("%d pairs", len(result.Pairs))
	}
	for index, pair := range result.Pairs {
		if len(pair.Probabilities) != 2 {
			t.Fatalf("pairs[%d]: %d probabilities", index, len(pair.Probabilities))
		}
		sum := float64(pair.Probabilities[0] + pair.Probabilities[1])
		if math.Abs(sum-1) > 1e-4 {
			t.Fatalf("pairs[%d]: probabilities sum to %f", index, sum)
		}
		best := 0
		if pair.Probabilities[1] > pair.Probabilities[0] {
			best = 1
		}
		if pair.Label != best {
			t.Fatalf("pairs[%d]: label %d is not the argmax of %v", index, pair.Label, pair.Probabilities)
		}
		if pair.Shortened || pair.Tokens < 4 {
			t.Fatalf("pairs[%d]: shortened %v, tokens %d", index, pair.Shortened, pair.Tokens)
		}
	}
	if result.Pairs[0].Label != 0 || result.Pairs[1].Label != 1 {
		t.Fatalf("labels %d and %d, want entailment then not_entailment", result.Pairs[0].Label, result.Pairs[1].Label)
	}

	// A pair over the limit is shortened with the flag.
	cut, err := model.LabelPairs(pairs[:1], &LabelOptions{TokenLimit: 8})
	if err != nil {
		t.Fatal(err)
	}
	if !cut.Pairs[0].Shortened || cut.Pairs[0].Tokens != 8 {
		t.Fatalf("a limit of 8: shortened %v, tokens %d", cut.Pairs[0].Shortened, cut.Pairs[0].Tokens)
	}

	// No pairs: no entries and no error; the wrong call: an argument error.
	empty, err := model.LabelPairs(nil, nil)
	if err != nil || len(empty.Pairs) != 0 || len(empty.Names) != 2 {
		t.Fatalf("no pairs: %v %+v", err, empty)
	}
	if _, err := model.LabelTokens([]string{"a"}, nil); !errors.Is(err, &Error{Code: CodeArgument}) {
		t.Fatalf("LabelTokens on a sequence classifier: %v", err)
	}
	if _, err := model.LabelPairs([]Pair{{"a\x00", "b"}}, nil); !errors.Is(err, &Error{Code: CodeArgument}) {
		t.Fatalf("a NUL in a pair: %v", err)
	}
}

func TestEmbeddingAFewTexts(t *testing.T) {
	model := loadTestModel(t)
	if model.Dimension() != 384 || model.TokenLimit() != 256 || model.Kind() != KindEmbed {
		t.Fatalf("dimension %d, token limit %d, kind %v; want 384, 256 and embed", model.Dimension(), model.TokenLimit(), model.Kind())
	}
	if model.LoadSeconds() <= 0 {
		t.Fatal("no load time")
	}
	texts := []string{"The quick brown fox jumps over the lazy dog.", "Ein kurzer Satz.", ""}
	result, err := model.Embed(texts, nil)
	if err != nil {
		t.Fatal(err)
	}
	if result.Dimension != 384 || len(result.Embeddings) != len(texts) {
		t.Fatalf("dimension %d, %d embeddings", result.Dimension, len(result.Embeddings))
	}
	for index, embedding := range result.Embeddings {
		if len(embedding.Vector) != 384 {
			t.Fatalf("texts[%d]: %d values", index, len(embedding.Vector))
		}
		var squares float64
		for _, value := range embedding.Vector {
			squares += float64(value) * float64(value)
		}
		if math.Abs(math.Sqrt(squares)-1) > 1e-3 {
			t.Fatalf("texts[%d]: length %f, want 1", index, math.Sqrt(squares))
		}
		if embedding.Shortened || embedding.Tokens < 2 {
			t.Fatalf("texts[%d]: shortened %v, tokens %d", index, embedding.Shortened, embedding.Tokens)
		}
	}
	// The empty text is the two special tokens alone.
	if result.Embeddings[2].Tokens != 2 {
		t.Fatalf("the empty text has %d tokens, want 2", result.Embeddings[2].Tokens)
	}

	// The options: a prefix changes the tokens, a limit shortens, a cut narrows.
	cut, err := model.Embed(texts[:1], &EmbedOptions{Prefix: "query: ", Dimensions: 16, TokenLimit: 4})
	if err != nil {
		t.Fatal(err)
	}
	if cut.Dimension != 16 || len(cut.Embeddings[0].Vector) != 16 {
		t.Fatalf("the cut gives %d values", len(cut.Embeddings[0].Vector))
	}
	if !cut.Embeddings[0].Shortened || cut.Embeddings[0].Tokens != 4 {
		t.Fatalf("a limit of 4: shortened %v, tokens %d", cut.Embeddings[0].Shortened, cut.Embeddings[0].Tokens)
	}

	// No texts: no embeddings and no error.
	empty, err := model.Embed(nil, nil)
	if err != nil || len(empty.Embeddings) != 0 || empty.Dimension != 384 {
		t.Fatalf("no texts: %v %+v", err, empty)
	}

	// A cut beyond the width: an argument error through the boundary.
	if _, err := model.Embed(texts[:1], &EmbedOptions{Dimensions: 4096}); !errors.Is(err, &Error{Code: CodeArgument}) {
		t.Fatalf("a cut beyond the width: %v", err)
	}
	// The label calls on an embedder: an argument error naming the call it takes.
	if _, err := model.LabelTokens(texts[:1], nil); !errors.Is(err, &Error{Code: CodeArgument}) {
		t.Fatalf("LabelTokens on an embedder: %v", err)
	}
}
