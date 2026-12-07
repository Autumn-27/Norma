package tool

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
)

func guardText(res Result) string {
	var b strings.Builder
	for _, c := range res.Content {
		b.WriteString(c.Text)
	}
	return b.String()
}

func fetchWith(t *testing.T, cfg WebFetchConfig, target string) Result {
	t.Helper()
	input, err := json.Marshal(map[string]any{"url": target, "extract": false})
	if err != nil {
		t.Fatal(err)
	}
	res, err := NewWebFetch(cfg).Call(context.Background(), input, nil)
	if err != nil {
		t.Fatal(err)
	}
	return res
}

// The guard must refuse before any request leaves the process.
func TestWebFetchGuardBlocksBeforeRequest(t *testing.T) {
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		_, _ = w.Write([]byte("<html><body>ok</body></html>"))
	}))
	defer srv.Close()

	res := fetchWith(t, WebFetchConfig{
		Guard: func(context.Context, string) string { return "blocked by policy" },
	}, srv.URL)

	if !res.IsError {
		t.Fatal("guarded fetch succeeded; expected a tool error")
	}
	if !strings.Contains(guardText(res), "blocked by policy") {
		t.Fatalf("error does not carry the reason: %q", guardText(res))
	}
	if hits.Load() != 0 {
		t.Fatalf("request reached the server %d times; the guard must run first", hits.Load())
	}
}

func TestWebFetchGuardAllowsWhenSilent(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte("<html><body>allowed</body></html>"))
	}))
	defer srv.Close()

	res := fetchWith(t, WebFetchConfig{
		Guard: func(context.Context, string) string { return "" },
	}, srv.URL)
	if res.IsError {
		t.Fatalf("allowed fetch failed: %q", guardText(res))
	}
}

func TestWebFetchNoGuardUnchanged(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte("<html><body>plain</body></html>"))
	}))
	defer srv.Close()

	if res := fetchWith(t, WebFetchConfig{}, srv.URL); res.IsError {
		t.Fatalf("unguarded fetch failed: %q", guardText(res))
	}
}

// net/http runs CheckRedirect before dialing the new URL, so a blocked hop is
// refused without resolving or contacting the destination.
func TestWebFetchGuardBlocksRedirectHop(t *testing.T) {
	var targetHits atomic.Int32
	target := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		targetHits.Add(1)
		_, _ = w.Write([]byte("should not be reached"))
	}))
	defer target.Close()

	redirector := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, "http://blocked.example/secret", http.StatusFound)
	}))
	defer redirector.Close()

	res := fetchWith(t, WebFetchConfig{
		Guard: func(_ context.Context, rawURL string) string {
			if strings.Contains(rawURL, "blocked.example") {
				return "blocked.example is off limits"
			}
			return ""
		},
	}, redirector.URL)

	if !res.IsError {
		t.Fatal("redirect to a blocked host was followed")
	}
	if !strings.Contains(guardText(res), "blocked.example") {
		t.Fatalf("error does not name the blocked host: %q", guardText(res))
	}
	if targetHits.Load() != 0 {
		t.Fatalf("blocked target was reached %d times", targetHits.Load())
	}
}

func TestWebFetchGuardCapsRedirects(t *testing.T) {
	g := guardRedirects(func(context.Context, string) string { return "" })
	if g == nil {
		t.Fatal("guardRedirects returned nil for a non-nil guard")
	}
	req, err := http.NewRequest(http.MethodGet, "http://ok.example/", nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := g(req, make([]*http.Request, maxFetchRedirects)); err == nil {
		t.Fatalf("guard followed %d redirects without stopping", maxFetchRedirects)
	}
	if guardRedirects(nil) != nil {
		t.Fatal("nil guard must not install a CheckRedirect hook")
	}
}
