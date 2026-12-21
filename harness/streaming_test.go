package harness

import (
	"context"
	"encoding/json"
	"iter"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Autumn-27/norma/llm"
	"github.com/Autumn-27/norma/permission"
	"github.com/Autumn-27/norma/tool"
)

// TestStreamingToolExecutionOverlapsStream proves FR-01.4: a read-only,
// concurrency-safe tool begins executing as soon as its tool_use block finishes
// streaming, while the rest of the assistant message is still being produced.
//
// The scripted model emits tool A, then tool B (whose start finalizes A and
// dispatches it), then BLOCKS — refusing to finish the message until A has
// actually run. If tools only ran after the stream completed, this would
// deadlock; the test's timeout would then fire.
func TestStreamingToolExecutionOverlapsStream(t *testing.T) {
	ran := make(chan string, 4)
	probe := tool.Build(tool.Spec{
		Name: "probe",
		Schema: map[string]any{
			"type":       "object",
			"properties": map[string]any{"id": map[string]any{"type": "string"}},
		},
		ReadOnly:   func(json.RawMessage) bool { return true },
		Concurrent: func(json.RawMessage) bool { return true },
		Permissions: func(context.Context, json.RawMessage, permission.Context) permission.Decision {
			return permission.Allowed()
		},
		Run: func(_ context.Context, in json.RawMessage, _ *tool.ToolContext) (tool.Result, error) {
			var v struct {
				ID string `json:"id"`
			}
			json.Unmarshal(in, &v)
			ran <- v.ID
			return tool.Text("ok"), nil
		},
	})

	var turn int32
	callModel := func(_ context.Context, _ llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
		n := atomic.AddInt32(&turn, 1)
		return func(yield func(llm.StreamEvent, error) bool) {
			if n > 1 { // second turn: finish.
				yield(llm.StreamEvent{Type: llm.SETextDelta, Text: "done"}, nil)
				yield(llm.StreamEvent{Type: llm.SEMessageDelta, StopReason: "end_turn"}, nil)
				yield(llm.StreamEvent{Type: llm.SEMessageStop}, nil)
				return
			}
			yield(llm.StreamEvent{Type: llm.SEToolUseStart, ToolID: "a", ToolName: "probe"}, nil)
			yield(llm.StreamEvent{Type: llm.SEToolInputJSON, Text: `{"id":"a"}`}, nil)
			// Starting B finalizes A, so A is dispatched and runs concurrently.
			yield(llm.StreamEvent{Type: llm.SEToolUseStart, ToolID: "b", ToolName: "probe"}, nil)
			yield(llm.StreamEvent{Type: llm.SEToolInputJSON, Text: `{"id":"b"}`}, nil)
			// Refuse to finish the message until A has actually executed.
			for v := range ran {
				if v == "a" {
					break
				}
			}
			yield(llm.StreamEvent{Type: llm.SEMessageDelta, StopReason: "tool_use"}, nil)
			yield(llm.StreamEvent{Type: llm.SEMessageStop}, nil)
		}
	}

	in := QueryInput{
		Messages:       []llm.Message{llm.UserText("go")},
		Tools:          tool.NewRegistry(probe),
		PermissionMode: permission.ModeBypass,
	}

	done := make(chan *Terminal, 1)
	go func() {
		var term *Terminal
		for ev, err := range Query(context.Background(), in, QueryDeps{CallModel: callModel}) {
			if err != nil {
				t.Errorf("event err: %v", err)
				break
			}
			if ev.Kind == KindResult {
				term = ev.Terminal
			}
		}
		done <- term
	}()

	select {
	case term := <-done:
		if term == nil || term.Reason != ReasonCompleted {
			t.Fatalf("terminal=%+v", term)
		}
		// Both probes produced tool_results, paired in order.
		results := term.Messages[2].Content
		if len(results) != 2 || results[0].ToolUseID != "a" || results[1].ToolUseID != "b" {
			t.Fatalf("results=%+v", results)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("deadlock: tool did not execute during streaming (FR-01.4 regression)")
	}
}

// newProbeTool builds a read-only probe tool that records the "id" of the
// input it actually received.
func newProbeTool(t *testing.T, got *string) tool.CoreTool {
	t.Helper()
	return tool.Build(tool.Spec{
		Name: "probe",
		Schema: map[string]any{
			"type":       "object",
			"properties": map[string]any{"id": map[string]any{"type": "string"}},
		},
		ReadOnly:   func(json.RawMessage) bool { return true },
		Concurrent: func(json.RawMessage) bool { return true },
		Permissions: func(context.Context, json.RawMessage, permission.Context) permission.Decision {
			return permission.Allowed()
		},
		Run: func(_ context.Context, in json.RawMessage, _ *tool.ToolContext) (tool.Result, error) {
			var v struct {
				ID string `json:"id"`
			}
			json.Unmarshal(in, &v)
			*got = v.ID
			return tool.Text("ok"), nil
		},
	})
}

// TestStreamTextDeltaInsideToolArgs reproduces a production failure: an
// OpenAI-compatible gateway (NIM, Qwen3.8) streams a trailing content delta
// ("\n\n") BETWEEN the last argument fragments of a tool call. Text deltas
// must not finalize the in-flight tool — doing so dispatches it with a
// truncated (invalid) input, which the "{}" fallback turns into a no-input
// run ("missing required property") while the recorded history keeps the
// real arguments.
func TestStreamTextDeltaInsideToolArgs(t *testing.T) {
	var got string
	probe := newProbeTool(t, &got)

	var turn int32
	callModel := func(_ context.Context, _ llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
		n := atomic.AddInt32(&turn, 1)
		return func(yield func(llm.StreamEvent, error) bool) {
			if n > 1 { // second turn: finish.
				yield(llm.StreamEvent{Type: llm.SETextDelta, Text: "done"}, nil)
				yield(llm.StreamEvent{Type: llm.SEMessageDelta, StopReason: "end_turn"}, nil)
				yield(llm.StreamEvent{Type: llm.SEMessageStop}, nil)
				return
			}
			// One tool call whose arguments span several frames, with a
			// trailing content delta interposed — exactly the gateway's
			// framing that broke production runs.
			yield(llm.StreamEvent{Type: llm.SEToolUseStart, ToolID: "a", ToolName: "probe"}, nil)
			yield(llm.StreamEvent{Type: llm.SEToolInputJSON, Text: `{"id":"par`}, nil)
			yield(llm.StreamEvent{Type: llm.SETextDelta, Text: "\n\n"}, nil)
			yield(llm.StreamEvent{Type: llm.SEToolInputJSON, Text: `tial"}`}, nil)
			yield(llm.StreamEvent{Type: llm.SEMessageDelta, StopReason: "tool_use"}, nil)
			yield(llm.StreamEvent{Type: llm.SEMessageStop}, nil)
		}
	}

	in := QueryInput{
		Messages:       []llm.Message{llm.UserText("go")},
		Tools:          tool.NewRegistry(probe),
		PermissionMode: permission.ModeBypass,
	}

	var term *Terminal
	for ev, err := range Query(context.Background(), in, QueryDeps{CallModel: callModel}) {
		if err != nil {
			t.Fatalf("event err: %v", err)
		}
		if ev.Kind == KindResult {
			term = ev.Terminal
		}
	}
	if term == nil || term.Reason != ReasonCompleted {
		t.Fatalf("terminal=%+v", term)
	}
	if got != "partial" {
		t.Fatalf("tool ran with id=%q, want %q (input truncated by mid-stream text delta)", got, "partial")
	}
	// The recorded assistant turn must show the same complete input the tool
	// actually ran with — no history/execution divergence.
	var asst *llm.Message
	for i := range term.Messages {
		if term.Messages[i].Role == llm.RoleAssistant {
			asst = &term.Messages[i]
			break
		}
	}
	if asst == nil {
		t.Fatalf("no assistant message: %+v", term.Messages)
	}
	for _, b := range asst.Content {
		if b.Type == llm.BlockToolUse && b.ID == "a" {
			if string(b.Input) != `{"id":"partial"}` {
				t.Fatalf("recorded input=%s, want the complete arguments", b.Input)
			}
		}
	}
}

// TestStreamParallelToolCallsWithTextBetween covers the parallel-call variant
// of the same failure: a stray text delta lands between two parallel tool
// calls, and the last call's final argument frame trails it. Both calls must
// run with their complete inputs.
func TestStreamParallelToolCallsWithTextBetween(t *testing.T) {
	ran := map[string]string{}
	var mu sync.Mutex
	probe := tool.Build(tool.Spec{
		Name: "probe",
		Schema: map[string]any{
			"type":       "object",
			"properties": map[string]any{"id": map[string]any{"type": "string"}},
		},
		ReadOnly:   func(json.RawMessage) bool { return true },
		Concurrent: func(json.RawMessage) bool { return true },
		Permissions: func(context.Context, json.RawMessage, permission.Context) permission.Decision {
			return permission.Allowed()
		},
		Run: func(_ context.Context, in json.RawMessage, _ *tool.ToolContext) (tool.Result, error) {
			var v struct {
				ID string `json:"id"`
			}
			json.Unmarshal(in, &v)
			mu.Lock()
			ran[v.ID] = "ran"
			mu.Unlock()
			return tool.Text("ok"), nil
		},
	})

	var turn int32
	callModel := func(_ context.Context, _ llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
		n := atomic.AddInt32(&turn, 1)
		return func(yield func(llm.StreamEvent, error) bool) {
			if n > 1 { // second turn: finish.
				yield(llm.StreamEvent{Type: llm.SETextDelta, Text: "done"}, nil)
				yield(llm.StreamEvent{Type: llm.SEMessageDelta, StopReason: "end_turn"}, nil)
				yield(llm.StreamEvent{Type: llm.SEMessageStop}, nil)
				return
			}
			yield(llm.StreamEvent{Type: llm.SEToolUseStart, ToolID: "a", ToolName: "probe"}, nil)
			yield(llm.StreamEvent{Type: llm.SEToolInputJSON, Text: `{"id":"first"}`}, nil)
			// Stray newline between the calls (the production framing).
			yield(llm.StreamEvent{Type: llm.SETextDelta, Text: "\n"}, nil)
			yield(llm.StreamEvent{Type: llm.SEToolUseStart, ToolID: "b", ToolName: "probe"}, nil)
			yield(llm.StreamEvent{Type: llm.SEToolInputJSON, Text: `{"id":"sec`}, nil)
			yield(llm.StreamEvent{Type: llm.SETextDelta, Text: "\n\n"}, nil)
			yield(llm.StreamEvent{Type: llm.SEToolInputJSON, Text: `ond"}`}, nil)
			yield(llm.StreamEvent{Type: llm.SEMessageDelta, StopReason: "tool_use"}, nil)
			yield(llm.StreamEvent{Type: llm.SEMessageStop}, nil)
		}
	}

	in := QueryInput{
		Messages:       []llm.Message{llm.UserText("go")},
		Tools:          tool.NewRegistry(probe),
		PermissionMode: permission.ModeBypass,
	}

	var term *Terminal
	for ev, err := range Query(context.Background(), in, QueryDeps{CallModel: callModel}) {
		if err != nil {
			t.Fatalf("event err: %v", err)
		}
		if ev.Kind == KindResult {
			term = ev.Terminal
		}
	}
	if term == nil || term.Reason != ReasonCompleted {
		t.Fatalf("terminal=%+v", term)
	}
	if len(ran) != 2 || ran["first"] == "" || ran["second"] == "" {
		t.Fatalf("tools ran=%v, want both calls with complete inputs", ran)
	}
}
