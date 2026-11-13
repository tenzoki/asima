package asima

import (
	"errors"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// The models the tests load when ASIMA_MODELS names the models directory,
// under their manifest directory names: the first embedder of the plan, the
// sentence-boundary model and the zero-shot classifier of step 37.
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
	if model.Dimension() != 0 || model.TokenLimit() != 0 || model.LoadSeconds() != 0 {
		t.Fatal("a closed model reports figures")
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
	root := os.Getenv("ASIMA_MODELS")
	if root == "" {
		t.Skip("ASIMA_MODELS does not name the models directory")
	}
	dir := filepath.Join(root, name)
	if _, err := os.Stat(filepath.Join(dir, "config.json")); err != nil {
		t.Skipf("%s is not fetched: %v", dir, err)
	}
	model, err := Load(dir, nil)
	if err != nil {
		t.Fatalf("Load(%s): %v", dir, err)
	}
	t.Cleanup(func() { _ = model.Close() })
	return model
}

func loadTestModel(t *testing.T) *Model {
	t.Helper()
	return loadNamedModel(t, testModel)
}

func TestLabellingTokens(t *testing.T) {
	model := loadNamedModel(t, testTokenModel)
	if model.Dimension() != 768 || model.TokenLimit() != 512 {
		t.Fatalf("dimension %d, token limit %d; want 768 and 512", model.Dimension(), model.TokenLimit())
	}
	texts := []string{"Das ist ein Satz. Und noch einer, der weitergeht. Ein dritter folgt", ""}
	options := &LabelOptions{Stride: 256, DropSpecialPositions: true, Threshold: 0.25}
	result, err := model.LabelTokens(texts, options)
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Names) != 1 || result.Names[0] != "LABEL_0" {
		t.Fatalf("names %v, want the one label of sat-3l-sm", result.Names)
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
	if err != nil || len(empty.Texts) != 0 || len(empty.Names) != 1 {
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
	if model.Dimension() != 1024 {
		t.Fatalf("dimension %d, want 1024", model.Dimension())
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
	if model.Dimension() != 384 || model.TokenLimit() != 256 {
		t.Fatalf("dimension %d, token limit %d; want 384 and 256", model.Dimension(), model.TokenLimit())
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
