package asima

import (
	"errors"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// The model the tests load when ASIMA_MODELS names the models directory:
// the first model of the plan, under its manifest directory name.
const testModel = "all-MiniLM-L6-v2"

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
	if model.Dimension() != 0 || model.TokenLimit() != 0 || model.LoadSeconds() != 0 {
		t.Fatal("a closed model reports figures")
	}
}

func loadTestModel(t *testing.T) *Model {
	t.Helper()
	root := os.Getenv("ASIMA_MODELS")
	if root == "" {
		t.Skip("ASIMA_MODELS does not name the models directory")
	}
	dir := filepath.Join(root, testModel)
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
}
