package compaction

import (
	"context"
	"testing"

	"github.com/Autumn-27/norma/llm"
)

// Cap==0 keeps the window-derived thresholds exactly as before.
func TestCapZeroKeepsDerivedThresholds(t *testing.T) {
	c := New(Config{ContextWindow: 200000}, nil) // eff=192000, growth=8000+15000
	if got, want := c.autoThreshold(), 179000; got != want {
		t.Errorf("autoThreshold=%d, want %d", got, want)
	}
	if got, want := c.microThreshold(), 115200; got != want { // 192000*6/10
		t.Errorf("microThreshold=%d, want %d", got, want)
	}
	if c.predictiveOver(169000) || !c.predictiveOver(169001) { // 169000+23000 == 192000
		t.Error("predictiveOver drifted from the derived boundary")
	}
}

// A Cap replaces both derived gates: the explicit gate sits at Cap and micro
// starts maxTurnGrowth() below it. MaxOutputTokens=20000 pins growth at 35000.
func TestCapReplacesThresholds(t *testing.T) {
	c := New(Config{ContextWindow: 1_000_000, MaxOutputTokens: 20000, Cap: 600000}, nil)
	if got, want := c.autoThreshold(), 600000; got != want {
		t.Errorf("autoThreshold=%d, want %d (Cap)", got, want)
	}
	if got, want := c.microThreshold(), 565000; got != want { // 600000 - 35000
		t.Errorf("microThreshold=%d, want %d", got, want)
	}
}

// A cap at or below maxTurnGrowth() leaves no micro band and no predictive band:
// microThreshold is 0 and only the explicit tok >= Cap gate compacts.
func TestCapTinySkipsMicro(t *testing.T) {
	rs := &recSummarizer{}
	c := New(Config{ContextWindow: 1_000_000, MaxOutputTokens: 20000, Cap: 20000}, rs.fn)
	if got := c.microThreshold(); got != 0 {
		t.Fatalf("microThreshold=%d, want 0 (Cap <= maxTurnGrowth)", got)
	}
	msgs := manyReadPairs(microKeepRecent + 5) // plenty of clearable results
	// Below the cap: neither micro-eviction nor a predictive summary.
	out := c.Pre(context.Background(), msgs, 19999)
	if n := countCleared(out); n != 0 {
		t.Fatalf("micro-eviction must be skipped when microThreshold<=0, cleared=%d", n)
	}
	if boundaryCount(out) != 0 || rs.calls != 0 {
		t.Fatalf("below the cap nothing may compact: boundaries=%d calls=%d", boundaryCount(out), rs.calls)
	}
	// At the cap: exactly one summary, still no micro-eviction.
	out = c.Pre(context.Background(), out, 20000)
	if n := countCleared(out); n != 0 {
		t.Fatalf("micro-eviction must stay off, cleared=%d", n)
	}
	if boundaryCount(out) != 1 || rs.calls != 1 {
		t.Fatalf("at the cap: boundaries=%d calls=%d, want 1/1", boundaryCount(out), rs.calls)
	}
}

// predictiveOver compares against the Cap, not the window: the derived 980000
// window would not trigger until 945001, but the 600000 cap triggers at 565001.
func TestPredictiveOverUsesCap(t *testing.T) {
	c := New(Config{ContextWindow: 1_000_000, MaxOutputTokens: 20000, Cap: 600000}, nil)
	cases := []struct {
		tok  int
		want bool
	}{
		{300000, false}, // under both
		{565000, false}, // +35000 == Cap, not strictly greater
		{565001, true},  // over the Cap, still under the derived window
		{600000, true},
	}
	for _, tc := range cases {
		if got := c.predictiveOver(tc.tok); got != tc.want {
			t.Errorf("predictiveOver(%d)=%v, want %v", tc.tok, got, tc.want)
		}
	}
}

// Cap==0 keeps the derived path for tiny windows too: even with a negative
// effective window (window <= reserve) micro still runs, as it did before Cap.
func TestCapZeroTinyWindowStillMicroCompacts(t *testing.T) {
	c := New(Config{ContextWindow: 4000, MaxOutputTokens: 20000}, nil) // eff=-16000
	msgs := manyReadPairs(microKeepRecent + 1)
	out := c.Pre(context.Background(), msgs, 1)
	if n := countCleared(out); n != 1 {
		t.Fatalf("derived path must still micro-compact, cleared=%d, want 1", n)
	}
}

// Realistic composition: 1M window, 500K cap, default 8K reserve → growth 23000,
// so the predictive gate opens at 477001 and micro starts in the same place.
func TestCapPreComposition(t *testing.T) {
	rs := &recSummarizer{}
	c := New(Config{ContextWindow: 1_000_000, Cap: 500_000}, rs.fn)
	const gate = 500_000 - 23_000 + 1 // 477001
	// (a) at the gate with clearable results, micro eviction alone defers the
	// summary on the same request.
	pairs := manyReadPairs(microKeepRecent + 5)
	out := c.Pre(context.Background(), pairs, gate)
	if countCleared(out) == 0 {
		t.Fatal("at Cap-growth+1 micro should evict old tool results")
	}
	if boundaryCount(out) != 0 || rs.calls != 0 {
		t.Fatalf("micro-evicted request must not summarize: boundaries=%d calls=%d", boundaryCount(out), rs.calls)
	}
	var msgs []llm.Message
	for range 12 {
		msgs = append(msgs, llm.UserText("small")) // nothing clearable
	}
	// (b) below the gate nothing happens, even across repeated requests.
	for range 5 {
		if out := c.Pre(context.Background(), msgs, gate-1); boundaryCount(out) != 0 || rs.calls != 0 {
			t.Fatalf("below Cap-growth must not compact: boundaries=%d calls=%d", boundaryCount(out), rs.calls)
		}
	}
	// (c) one token over the gate compacts exactly once.
	out = c.Pre(context.Background(), msgs, gate)
	if boundaryCount(out) != 1 || rs.calls != 1 {
		t.Fatalf("at Cap-growth+1: boundaries=%d calls=%d, want 1/1", boundaryCount(out), rs.calls)
	}
	// (d) the compacted view is small again: a fresh estimate must not re-compact.
	if out := c.Pre(context.Background(), out, 0); boundaryCount(out) != 1 || rs.calls != 1 {
		t.Fatalf("post-compaction view re-compacted: boundaries=%d calls=%d", boundaryCount(out), rs.calls)
	}
}
