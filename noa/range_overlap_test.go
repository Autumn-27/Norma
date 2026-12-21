package noa

import (
	"strings"
	"testing"
)

func TestApplyCompressionOverlapAfterPairAdjustment(t *testing.T) {
	for _, tc := range []struct {
		name        string
		left, right CoreMessage
	}{
		{"tool pair", call("call", "read1", "Read"), result("result", "read1", "Read")},
		{"reasoning", think("thought"), msg("answer", RoleAssistant, CTText, "answer")},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Adjacent requests expand to cover the same exchange. Keep the
			// earlier span and leave the unrelated third range untouched.
			msgs, _ := fixture(t, 6, 6000)
			msgs[2], msgs[3] = tc.left, tc.right
			msgs[4].Role = RoleUser // end the assistant burst
			cfg := DefaultConfig(200000)
			view := ProcessTurn(ProcessTurnInput{Messages: msgs, State: CreateInitialState("sess", "/archive"), Config: cfg})
			arch := newMemArchiver()
			res := ApplyCompression(ApplyInput{
				Ranges: []CompressRange{
					{StartRef: "m00002", EndRef: "m00003", Summary: longSummary},
					{StartRef: "m00004", EndRef: "m00005", Summary: longSummary},
					{StartRef: "m00006", EndRef: "m00007", Summary: longSummary},
				},
				Messages: view.Messages, State: view.State, Config: cfg, CallID: "c", Archiver: arch,
			})
			if len(res.Errors) != 0 {
				t.Fatal(res.Errors)
			}
			if len(res.BlocksCreated) != 2 || arch.count() != 2 {
				t.Fatalf("created %d blocks and %d archives, want 2 of each", len(res.BlocksCreated), arch.count())
			}
			first, last := res.BlocksCreated[0], res.BlocksCreated[1]
			if first.StartRef != "m00002" || first.EndRef != "m00004" || last.StartRef != "m00006" || last.EndRef != "m00007" {
				t.Fatalf("unexpected spans: %s..%s, %s..%s", first.StartRef, first.EndRef, last.StartRef, last.EndRef)
			}
			if !strings.Contains(strings.Join(res.Warnings, "\n"), "overlaps an earlier range") {
				t.Fatalf("missing overlap warning: %v", res.Warnings)
			}
			covered := CoveredMessageIDs(res.State)
			if !covered[tc.left.ID] || !covered[tc.right.ID] || covered[msgs[4].ID] {
				t.Fatalf("expected the complete pair and no extra user message, got %v", covered)
			}
		})
	}
}

func TestPairOverlapDoesNotInflateSizeGate(t *testing.T) {
	msgs, _ := fixture(t, 4, 6000)
	msgs[1] = call("call", "lookup", "Read")
	msgs[1].Text = "{}"
	msgs[2] = result("result", "lookup", "Read")
	msgs[2].Text = strings.Repeat("x", 6000)
	cfg := DefaultConfig(200000)
	view := ProcessTurn(ProcessTurnInput{Messages: msgs, State: CreateInitialState("sess", "/archive"), Config: cfg})
	arch := newMemArchiver()
	// The earlier request is too small on its own. Neither automatic
	// widening nor the skipped request should count the large result.
	res := ApplyCompression(ApplyInput{
		Ranges: []CompressRange{
			{StartRef: "m00003", EndRef: "m00003", Summary: longSummary},
			{StartRef: "m00002", EndRef: "m00002", Summary: longSummary},
		},
		Messages: view.Messages, State: view.State, Config: cfg, CallID: "c", Archiver: arch,
	})
	if len(res.Errors) != 1 || !strings.Contains(res.Errors[0], "too small") || arch.count() != 0 || len(res.State.Blocks) != 0 {
		t.Fatalf("expected atomic size rejection, got %v and %d archives", res.Errors, arch.count())
	}
}
