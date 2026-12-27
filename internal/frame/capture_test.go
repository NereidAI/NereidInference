// Copyright (C) 2026 NereidAI
// SPDX-License-Identifier: Apache-2.0

package frame

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func captureCode(t *testing.T, err error) string {
	t.Helper()
	if err == nil {
		t.Fatal("expected capture error, got nil")
	}
	var ce *CaptureError
	if !errors.As(err, &ce) {
		t.Fatalf("error %v (%T) is not *CaptureError", err, err)
	}
	return ce.Code
}

func sourceCount(m *Manager) int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return len(m.sources)
}

func TestManagerCaptureJPEGOneShotSuccess(t *testing.T) {
	raw := mustJPEG(t)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "image/jpeg")
		_, _ = w.Write(raw)
	}))
	defer srv.Close()

	m, err := NewManager(DefaultFFmpegConfig(), nil)
	if err != nil {
		t.Fatal(err)
	}
	defer m.StopAll()

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	f, err := m.Capture(ctx, ResolvedRef{Kind: "jpeg", URL: srv.URL})
	if err != nil {
		t.Fatal(err)
	}
	if f.Encoding != JPEG || f.Width != 2 || f.Height != 1 {
		t.Fatalf("unexpected frame %+v", f)
	}
	if !bytes.Equal(f.Bytes, raw) {
		t.Fatal("captured JPEG bytes differ from source response")
	}
}

func TestManagerCaptureJPEGErrors(t *testing.T) {
	m, err := NewManager(DefaultFFmpegConfig(), nil)
	if err != nil {
		t.Fatal(err)
	}
	defer m.StopAll()

	t.Run("non-200", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.WriteHeader(http.StatusServiceUnavailable)
		}))
		defer srv.Close()
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		_, err := m.Capture(ctx, ResolvedRef{Kind: "jpeg", URL: srv.URL})
		if got := captureCode(t, err); got != CaptureCodeSourceUnavailable {
			t.Fatalf("code = %q, want %q", got, CaptureCodeSourceUnavailable)
		}
	})

	t.Run("invalid-image", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			_, _ = w.Write([]byte("not a jpeg"))
		}))
		defer srv.Close()
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		_, err := m.Capture(ctx, ResolvedRef{Kind: "jpeg", URL: srv.URL})
		if got := captureCode(t, err); got != CaptureCodeNonImage {
			t.Fatalf("code = %q, want %q", got, CaptureCodeNonImage)
		}
	})

	t.Run("oversized", func(t *testing.T) {
		body := bytes.Repeat([]byte{'x'}, maxFrameBytes+1)
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			_, _ = w.Write(body)
		}))
		defer srv.Close()
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_, err := m.Capture(ctx, ResolvedRef{Kind: "jpeg", URL: srv.URL})
		if got := captureCode(t, err); got != CaptureCodeOversizedFrame {
			t.Fatalf("code = %q, want %q", got, CaptureCodeOversizedFrame)
		}
	})

	t.Run("timeout", func(t *testing.T) {
		release := make(chan struct{})
		defer close(release)
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			select {
			case <-r.Context().Done():
			case <-release:
			}
		}))
		defer srv.Close()
		ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
		defer cancel()
		_, err := m.Capture(ctx, ResolvedRef{Kind: "jpeg", URL: srv.URL})
		if got := captureCode(t, err); got != CaptureCodeTimeout {
			t.Fatalf("code = %q, want %q", got, CaptureCodeTimeout)
		}
	})

	t.Run("canceled", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.WriteHeader(http.StatusOK)
		}))
		defer srv.Close()
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err := m.Capture(ctx, ResolvedRef{Kind: "jpeg", URL: srv.URL})
		if got := captureCode(t, err); got != CaptureCodeCanceled {
			t.Fatalf("code = %q, want %q", got, CaptureCodeCanceled)
		}
	})

	t.Run("redacts-credentials", func(t *testing.T) {
		lis, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		addr := lis.Addr().String()
		_ = lis.Close()
		url := fmt.Sprintf("http://viewer:supersecret@%s/snapshot.jpg", addr)
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		_, err = m.Capture(ctx, ResolvedRef{Kind: "jpeg", URL: url})
		if got := captureCode(t, err); got != CaptureCodeSourceUnavailable {
			t.Fatalf("code = %q, want %q", got, CaptureCodeSourceUnavailable)
		}
		if strings.Contains(err.Error(), "supersecret") || strings.Contains(err.Error(), "viewer:") {
			t.Fatalf("capture error leaked credentials: %v", err)
		}
		if !strings.Contains(err.Error(), "http://***@") {
			t.Fatalf("capture error did not use redacted URL form: %v", err)
		}
	})
}

func TestManagerCaptureONVIFSnapshotOneShot(t *testing.T) {
	jpegBytes := mustJPEG(t)
	payload := map[string]any{
		"event": map[string]any{
			"readings": []map[string]any{{
				"resourceName": "Snapshot",
				"valueType":    "Binary",
				"mediaType":    "image/jpeg",
				"binaryValue":  base64.StdEncoding.EncodeToString(jpegBytes),
			}},
		},
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(payload)
	}))
	defer srv.Close()

	m, err := NewManager(DefaultFFmpegConfig(), nil)
	if err != nil {
		t.Fatal(err)
	}
	defer m.StopAll()

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	f, err := m.Capture(ctx, ResolvedRef{Kind: "onvif-snapshot", URL: srv.URL})
	if err != nil {
		t.Fatal(err)
	}
	if f.Encoding != JPEG || f.Width != 2 || f.Height != 1 || !bytes.Equal(f.Bytes, jpegBytes) {
		t.Fatalf("unexpected snapshot frame %+v", f)
	}

	for name, tc := range map[string]struct {
		body string
		want string
	}{
		"malformed-json": {
			body: "{",
			want: CaptureCodeInvalidSnapshotEnvelope,
		},
		"missing-reading": {
			body: `{"event":{"readings":[]}}`,
			want: CaptureCodeInvalidSnapshotEnvelope,
		},
		"invalid-base64": {
			body: `{"event":{"readings":[{"valueType":"Binary","binaryValue":"%%%"}]}}`,
			want: CaptureCodeInvalidSnapshotEnvelope,
		},
		"non-image-binary": {
			body: `{"event":{"readings":[{"valueType":"Binary","binaryValue":"` +
				base64.StdEncoding.EncodeToString([]byte("not jpeg")) + `"}]}}`,
			want: CaptureCodeNonImage,
		},
	} {
		t.Run(name, func(t *testing.T) {
			bad := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				_, _ = w.Write([]byte(tc.body))
			}))
			defer bad.Close()
			ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
			defer cancel()
			_, err := m.Capture(ctx, ResolvedRef{Kind: "onvif-snapshot", URL: bad.URL})
			if got := captureCode(t, err); got != tc.want {
				t.Fatalf("code = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestManagerCaptureReleasesStreamingSourceOnTimeout(t *testing.T) {
	release := make(chan struct{})
	handlerDone := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		defer close(handlerDone)
		w.Header().Set("Content-Type", "multipart/x-mixed-replace; boundary=frameboundary")
		w.WriteHeader(http.StatusOK)
		if f, ok := w.(http.Flusher); ok {
			f.Flush()
		}
		select {
		case <-r.Context().Done():
		case <-release:
		}
	}))
	defer srv.Close()
	defer close(release)

	m, err := NewManager(DefaultFFmpegConfig(), nil)
	if err != nil {
		t.Fatal(err)
	}
	defer m.StopAll()

	ctx, cancel := context.WithTimeout(context.Background(), 80*time.Millisecond)
	defer cancel()
	_, err = m.Capture(ctx, ResolvedRef{Kind: "mpjpeg", URL: srv.URL})
	if got := captureCode(t, err); got != CaptureCodeTimeout {
		t.Fatalf("code = %q, want %q", got, CaptureCodeTimeout)
	}
	if got := sourceCount(m); got != 0 {
		t.Fatalf("capture left %d streaming source(s) registered after timeout", got)
	}
	select {
	case <-handlerDone:
	case <-time.After(2 * time.Second):
		t.Fatal("streaming source request was not canceled after capture cleanup")
	}
}

func TestManagerCaptureRTSPReusesFFmpegOneShot(t *testing.T) {
	dir := t.TempDir()
	probe := filepath.Join(dir, "ffprobe")
	ffmpeg := filepath.Join(dir, "ffmpeg")
	// #nosec G306 -- test fixture scripts must be executable
	if err := os.WriteFile(probe, []byte("#!/bin/sh\nprintf '%s\\n' '{\"streams\":[{\"width\":2,\"height\":1}]}'\n"), 0o700); err != nil {
		t.Fatal(err)
	}
	// #nosec G306 -- test fixture scripts must be executable
	if err := os.WriteFile(ffmpeg, []byte("#!/bin/sh\nhead -c 6 /dev/zero\n"), 0o700); err != nil {
		t.Fatal(err)
	}
	cfg := DefaultFFmpegConfig()
	cfg.Bin = ffmpeg
	cfg.ProbeBin = probe
	cfg.AuthChallengeNormalize = false
	cfg.ConnectTimeoutSec = 1
	m, err := NewManager(cfg, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer m.StopAll()

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	f, err := m.Capture(ctx, ResolvedRef{Kind: "rtsp", URL: "rtsp://camera.invalid/live"})
	if err != nil {
		t.Fatal(err)
	}
	if f.Encoding != RGB24 || f.Width != 2 || f.Height != 1 || len(f.Bytes) != 6 {
		t.Fatalf("unexpected RTSP frame %+v", f)
	}
	if got := sourceCount(m); got != 0 {
		t.Fatalf("one-shot RTSP capture left %d source(s) registered", got)
	}
}
