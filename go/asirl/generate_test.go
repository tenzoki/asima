package asirl

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

// The generative models of the set, by their manifest directory names. The
// tests load each once, from build/asirl-cache/ where the routed
// configuration's cached file must already lie: a test never builds one
// (the 9B's file is about 6 GiB, the 14B's about 14 GiB), and skips the
// model by name where none lies there.
const (
	generativeModel = "qwen3.5-9b"
	otherGenerative = "ministral-3-14b"
)

// The variables of the 9B's requests: thinking off, as the harness's
// request sets render it.
var noThinking = map[string]any{"enable_thinking": false}

var shared = struct {
	sync.Mutex
	models map[string]*Model
}{models: map[string]*Model{}}

func TestMain(m *testing.M) {
	code := m.Run()
	shared.Lock()
	for _, model := range shared.models {
		_ = model.Close()
	}
	shared.Unlock()
	os.Exit(code)
}

// sharedGenerative loads the generative model name once for every test,
// or skips: ASIRL_MODELS unset, the model not fetched, or no cached file
// of it under build/asirl-cache/.
func sharedGenerative(t *testing.T, name string) *Model {
	t.Helper()
	root := os.Getenv("ASIRL_MODELS")
	if root == "" {
		t.Skip("ASIRL_MODELS does not name the models directory")
	}
	dir := filepath.Join(root, name)
	if _, err := os.Stat(filepath.Join(dir, "config.json")); err != nil {
		t.Skipf("%s is not fetched: %v", dir, err)
	}
	options := routedOptions(t)
	cached, _ := filepath.Glob(filepath.Join(options.CacheDir, name+"-*"))
	built := false
	for _, path := range cached {
		if !strings.HasSuffix(path, ".lock") {
			built = true
		}
	}
	if !built {
		t.Skipf("%s: no cached file under %s; make configurations PROJECT=asirl MODEL=%s builds it", name, options.CacheDir, name)
	}
	shared.Lock()
	defer shared.Unlock()
	if model, ok := shared.models[name]; ok {
		return model
	}
	model, err := Load(dir, options)
	if err != nil {
		t.Fatalf("Load(%s): %v", dir, err)
	}
	if model.CacheState() != CacheHit {
		t.Fatalf("%s: the load reports the cache state %v, not hit", name, model.CacheState())
	}
	shared.models[name] = model
	return model
}

func chat(text string) []Message {
	return []Message{{Role: "system", Content: "You are a concise assistant."}, {Role: "user", Content: text}}
}

func generate(t *testing.T, model *Model, prompt Prompt, options GenerateOptions) *Generation {
	t.Helper()
	generated, err := model.Generate(prompt, &options)
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	return generated
}

func TestTheStopCausesAndTheGenerativeKindCarryTheirNames(t *testing.T) {
	if StopNone.String() != "none" || StopEndToken.String() != "end_token" || StopSequence.String() != "stop_sequence" || StopLimit.String() != "limit" || StopCause(9).String() != "stop cause 9" {
		t.Fatalf("StopCause.String: %q %q %q %q %q", StopNone, StopEndToken, StopSequence, StopLimit, StopCause(9))
	}
	if KindGenerate.String() != "generate" {
		t.Fatalf("KindGenerate.String() = %q", KindGenerate.String())
	}
	if _, err := (&Model{}).Generate(Prompt{Text: "x"}, nil); !errors.Is(err, &Error{Code: CodeArgument}) {
		t.Fatalf("Generate on a closed model: %v", err)
	}
	if _, err := (&Model{}).Score([]uint32{1}); !errors.Is(err, &Error{Code: CodeArgument}) {
		t.Fatalf("Score on a closed model: %v", err)
	}
}

func TestAnEncoderRefusesGenerationNamingItsCall(t *testing.T) {
	model := loadTestModel(t)
	_, err := model.Generate(Prompt{Text: "Hello"}, nil)
	if !errors.Is(err, &Error{Code: CodeArgument}) || !strings.Contains(err.Error(), "embed") {
		t.Fatalf("Generate on an embedder: %v, want CodeArgument naming embed", err)
	}
	if _, err := model.Score([]uint32{1, 2}); !errors.Is(err, &Error{Code: CodeArgument}) {
		t.Fatalf("Score on an embedder: %v", err)
	}
}

func TestBothGenerativeModelsAnswerTheGenerateKindAndRefuseTheEncoderCalls(t *testing.T) {
	for _, name := range []string{generativeModel, otherGenerative} {
		t.Run(name, func(t *testing.T) {
			model := sharedGenerative(t, name)
			if model.Kind() != KindGenerate {
				t.Fatalf("%s: Kind() = %v, want generate", name, model.Kind())
			}
			_, err := model.Embed([]string{"a text"}, nil)
			if !errors.Is(err, &Error{Code: CodeArgument}) || !strings.Contains(err.Error(), "generate") {
				t.Fatalf("%s: Embed on a generative model: %v, want CodeArgument naming generate", name, err)
			}
			if _, err := model.LabelTokens([]string{"a text"}, nil); !errors.Is(err, &Error{Code: CodeArgument}) {
				t.Fatalf("%s: LabelTokens on a generative model: %v", name, err)
			}
		})
	}
}

// TestStreamAndCompleteGiveTheSameText runs on both generative models: the
// pieces of a stream joined are the complete form's text, with the same
// token count and stop cause.
func TestStreamAndCompleteGiveTheSameText(t *testing.T) {
	for _, name := range []string{generativeModel, otherGenerative} {
		t.Run(name, func(t *testing.T) {
			model := sharedGenerative(t, name)
			prompt := Prompt{Messages: chat("Name three colours of the rainbow.")}
			if name == generativeModel {
				prompt.Variables = noThinking
			}
			options := GenerateOptions{MaxTokens: 24, IgnoreEndToken: true}
			whole := generate(t, model, prompt, options)
			stream, err := model.GenerateStream(prompt, &options)
			if err != nil {
				t.Fatalf("GenerateStream: %v", err)
			}
			var pieces []string
			for {
				piece, done, err := stream.Next()
				if err != nil {
					t.Fatalf("Next: %v", err)
				}
				if done {
					break
				}
				pieces = append(pieces, piece)
			}
			joined := strings.Join(pieces, "")
			if joined != whole.Text || stream.Text() != whole.Text {
				t.Fatalf("the stream gave %q, the complete form %q", joined, whole.Text)
			}
			if stream.TokenCount() != 24 || whole.Tokens != 24 || stream.StopCause() != StopLimit || whole.StopCause != StopLimit {
				t.Fatalf("tokens %d and %d, causes %v and %v; want 24 and limit", stream.TokenCount(), whole.Tokens, stream.StopCause(), whole.StopCause)
			}
			if len(pieces) != 24 || stream.PromptTokens() != whole.PromptTokens || whole.PromptTokens == 0 {
				t.Fatalf("%d pieces for 24 tokens, prompt tokens %d and %d", len(pieces), stream.PromptTokens(), whole.PromptTokens)
			}
			if strings.TrimSpace(whole.Text) == "" {
				t.Fatalf("%s generated no text", name)
			}
			t.Logf("%s: %q", name, whole.Text)
		})
	}
}

func TestTemperatureZeroGivesTheSameTextInTwentyRuns(t *testing.T) {
	model := sharedGenerative(t, generativeModel)
	prompt := Prompt{Messages: chat("Write one sentence about the sea."), Variables: noThinking}
	options := GenerateOptions{MaxTokens: 16, IgnoreEndToken: true}
	first := generate(t, model, prompt, options)
	for run := 1; run < 20; run++ {
		again := generate(t, model, prompt, options)
		if again.Text != first.Text {
			t.Fatalf("run %d gave %q, run 0 %q", run, again.Text, first.Text)
		}
	}
}

func TestATemperatureAboveZeroDrawsBySeed(t *testing.T) {
	model := sharedGenerative(t, generativeModel)
	prompt := Prompt{Messages: chat("Invent a name for a ship."), Variables: noThinking}
	options := GenerateOptions{Temperature: 1.0, Seed: 1, MaxTokens: 24, IgnoreEndToken: true}
	one := generate(t, model, prompt, options)
	if again := generate(t, model, prompt, options); again.Text != one.Text {
		t.Fatalf("the same seed drew %q and %q", one.Text, again.Text)
	}
	greedy := generate(t, model, prompt, GenerateOptions{MaxTokens: 24, IgnoreEndToken: true})
	differs := one.Text != greedy.Text
	for seed := uint64(2); seed < 6 && !differs; seed++ {
		options.Seed = seed
		differs = generate(t, model, prompt, options).Text != greedy.Text
	}
	if !differs {
		t.Fatalf("five seeds at temperature 1 drew the greedy text %q", greedy.Text)
	}
}

// TestTopKOfOneAndASmallTopPAreGreedy: a draw that keeps only the most
// likely token gives the greedy text at any temperature.
func TestTopKOfOneAndASmallTopPAreGreedy(t *testing.T) {
	model := sharedGenerative(t, generativeModel)
	prompt := Prompt{Messages: chat("Invent a name for a ship."), Variables: noThinking}
	greedy := generate(t, model, prompt, GenerateOptions{MaxTokens: 24, IgnoreEndToken: true})
	topK := generate(t, model, prompt, GenerateOptions{Temperature: 1.5, TopK: 1, Seed: 3, MaxTokens: 24, IgnoreEndToken: true})
	topP := generate(t, model, prompt, GenerateOptions{Temperature: 1.5, TopP: 0.01, Seed: 3, MaxTokens: 24, IgnoreEndToken: true})
	if topK.Text != greedy.Text || topP.Text != greedy.Text {
		t.Fatalf("greedy %q, top-k 1 %q, top-p 0.01 %q", greedy.Text, topK.Text, topP.Text)
	}
	wide := generate(t, model, prompt, GenerateOptions{Temperature: 1.5, TopK: 50, Seed: 3, MaxTokens: 24, IgnoreEndToken: true})
	if wide.Text == greedy.Text {
		t.Fatalf("top-k 50 at temperature 1.5 drew the greedy text %q", greedy.Text)
	}
}

func TestARepetitionPenaltyChangesTheGreedyText(t *testing.T) {
	model := sharedGenerative(t, generativeModel)
	prompt := Prompt{Messages: chat("Repeat the word 'echo' ten times, separated by spaces."), Variables: noThinking}
	plain := generate(t, model, prompt, GenerateOptions{MaxTokens: 24, IgnoreEndToken: true})
	penalised := generate(t, model, prompt, GenerateOptions{RepetitionPenalty: 1.8, MaxTokens: 24, IgnoreEndToken: true})
	if plain.Text == penalised.Text {
		t.Fatalf("a penalty of 1.8 left the text %q unchanged", plain.Text)
	}
	if strings.Count(penalised.Text, "echo") >= strings.Count(plain.Text, "echo") {
		t.Fatalf("the penalty repeats 'echo' as often: %q against %q", penalised.Text, plain.Text)
	}
	t.Logf("plain %q; penalised %q", plain.Text, penalised.Text)
}

func TestMaxTokensAndAStopSequenceEndTheText(t *testing.T) {
	model := sharedGenerative(t, generativeModel)
	prompt := Prompt{Messages: chat("Count from one to twenty in words, separated by commas."), Variables: noThinking}
	long := generate(t, model, prompt, GenerateOptions{MaxTokens: 32, IgnoreEndToken: true})
	short := generate(t, model, prompt, GenerateOptions{MaxTokens: 8, IgnoreEndToken: true})
	if short.Tokens != 8 || short.StopCause != StopLimit || !strings.HasPrefix(long.Text, short.Text) || len(short.Text) >= len(long.Text) {
		t.Fatalf("8 tokens gave %q (%d, %v), 32 tokens %q", short.Text, short.Tokens, short.StopCause, long.Text)
	}
	// A stop sequence taken from the middle of the long text.
	words := strings.Fields(long.Text)
	if len(words) < 4 {
		t.Fatalf("too short a text to cut: %q", long.Text)
	}
	stop := words[len(words)/2]
	at := strings.Index(long.Text, stop)
	stopped := generate(t, model, prompt, GenerateOptions{MaxTokens: 32, IgnoreEndToken: true, Stop: []string{stop}})
	if stopped.StopCause != StopSequence || stopped.Text != long.Text[:at] || stopped.Tokens >= 32 {
		t.Fatalf("stop %q gave %q (%d tokens, %v), want %q", stop, stopped.Text, stopped.Tokens, stopped.StopCause, long.Text[:at])
	}
}

func TestTheEndTokenEndsTheTextUnlessIgnored(t *testing.T) {
	model := sharedGenerative(t, generativeModel)
	prompt := Prompt{Messages: chat("Reply with the single word OK and nothing else."), Variables: noThinking}
	ended := generate(t, model, prompt, GenerateOptions{MaxTokens: 48})
	if ended.StopCause != StopEndToken || ended.Tokens >= 48 {
		t.Fatalf("the reply %q took %d tokens and ended by %v, want an end token", ended.Text, ended.Tokens, ended.StopCause)
	}
	ignored := generate(t, model, prompt, GenerateOptions{MaxTokens: 48, IgnoreEndToken: true})
	if ignored.StopCause != StopLimit || ignored.Tokens != 48 || !strings.HasPrefix(ignored.Text, ended.Text) {
		t.Fatalf("past the end token: %q, %d tokens, %v; ended %q", ignored.Text, ignored.Tokens, ignored.StopCause, ended.Text)
	}
	t.Logf("ended after %d tokens: %q", ended.Tokens, ended.Text)
}

func TestAPromptBeyondTheContextAndBadOptionsAreRefused(t *testing.T) {
	model := sharedGenerative(t, generativeModel)
	prompt := Prompt{Messages: chat("Hi"), Variables: noThinking}
	for _, options := range []GenerateOptions{{MaxTokens: 1 << 20}, {Temperature: -1}, {TopP: 2}, {Stop: []string{""}}} {
		if _, err := model.Generate(prompt, &options); !errors.Is(err, &Error{Code: CodeArgument}) {
			t.Fatalf("options %+v: %v, want CodeArgument", options, err)
		}
	}
	if _, err := model.Generate(Prompt{}, nil); !errors.Is(err, &Error{Code: CodeArgument}) {
		t.Fatalf("an empty prompt: %v", err)
	}
	if _, err := model.Generate(Prompt{Text: "a", Messages: chat("b")}, nil); !errors.Is(err, &Error{Code: CodeArgument}) {
		t.Fatalf("a text and messages: %v", err)
	}
	// The model still answers after the refusals.
	if generated := generate(t, model, prompt, GenerateOptions{MaxTokens: 2, IgnoreEndToken: true}); generated.Tokens != 2 {
		t.Fatalf("after the refusals: %+v", generated)
	}
}

// TestGenerationsFromSeveralGoroutinesWaitForEachOther: one generation runs
// on a model at a time, so concurrent calls give what serial calls give.
func TestGenerationsFromSeveralGoroutinesWaitForEachOther(t *testing.T) {
	model := sharedGenerative(t, generativeModel)
	prompts := []string{"Name a fruit.", "Name a tree.", "Name a river."}
	options := GenerateOptions{MaxTokens: 12, IgnoreEndToken: true}
	serial := make([]string, len(prompts))
	for index, text := range prompts {
		serial[index] = generate(t, model, Prompt{Messages: chat(text), Variables: noThinking}, options).Text
	}
	parallel := make([]string, len(prompts))
	failures := make([]error, len(prompts))
	var group sync.WaitGroup
	for index, text := range prompts {
		group.Add(1)
		go func() {
			defer group.Done()
			generated, err := model.Generate(Prompt{Messages: chat(text), Variables: noThinking}, &options)
			if err != nil {
				failures[index] = err
				return
			}
			parallel[index] = generated.Text
		}()
	}
	group.Wait()
	for index := range prompts {
		if failures[index] != nil || parallel[index] != serial[index] {
			t.Fatalf("prompt %d: %q (%v) from a goroutine, %q serially", index, parallel[index], failures[index], serial[index])
		}
	}
}

// TestScoreFollowsTheReferenceContinuation feeds the shortest check prompt
// of the generation reference with its continuation and holds the most
// likely tokens Score returns to the reference's continuation at nine in
// ten positions or more: a smoke test of the call the harness's closeness
// record is written through, not the bar.
func TestScoreFollowsTheReferenceContinuation(t *testing.T) {
	model := sharedGenerative(t, generativeModel)
	text, err := os.ReadFile(filepath.Join("..", "..", "bench", "reference", generativeModel, "generation.json"))
	if err != nil {
		t.Skipf("no generation reference: %v", err)
	}
	var reference struct {
		Prompts []struct {
			ID           string   `json:"id"`
			Prompt       []uint32 `json:"prompt_ids"`
			Continuation []uint32 `json:"continuation_ids"`
		} `json:"prompts"`
	}
	if err := json.Unmarshal(text, &reference); err != nil {
		t.Fatal(err)
	}
	shortest := reference.Prompts[0]
	for _, prompt := range reference.Prompts {
		if len(prompt.Prompt) < len(shortest.Prompt) {
			shortest = prompt
		}
	}
	sequence := append(append([]uint32{}, shortest.Prompt...), shortest.Continuation...)
	next, err := model.Score(sequence)
	if err != nil {
		t.Fatalf("Score: %v", err)
	}
	if len(next) != len(sequence) {
		t.Fatalf("Score returned %d tokens for %d ids", len(next), len(sequence))
	}
	equal := 0
	for index, id := range shortest.Continuation {
		if next[len(shortest.Prompt)-1+index] == id {
			equal++
		}
	}
	if equal*10 < len(shortest.Continuation)*9 {
		t.Fatalf("%s: %d of %d continuation positions agree", shortest.ID, equal, len(shortest.Continuation))
	}
	t.Logf("%s: %d of %d continuation positions agree with the reference", shortest.ID, equal, len(shortest.Continuation))
}
