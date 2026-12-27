// Copyright (C) 2026 NereidAI
// SPDX-License-Identifier: Apache-2.0

package frame

import (
	"context"
	"errors"
	"fmt"
	"net"
)

// Transport-safe capture error codes. Callers (job/driver and media
// handoff consumers) rely on these stable values; error text is diagnostic
// only and has credentials redacted before it leaves this package.
const (
	CaptureCodeSourceUnavailable       = "capture-source-unavailable"
	CaptureCodeTimeout                 = "capture-timeout"
	CaptureCodeCanceled                = "capture-canceled"
	CaptureCodeNonImage                = "capture-non-image"
	CaptureCodeOversizedFrame          = "capture-oversized-frame"
	CaptureCodeInvalidSnapshotEnvelope = "capture-invalid-snapshot-envelope"
	CaptureCodeRequestInvalid          = "capture-request-invalid"
	CaptureCodeFormatUnsupported       = "capture-format-unsupported"
	CaptureCodeResolutionUnsupported   = "capture-resolution-unsupported"
)

// CaptureError is a structured one-shot capture failure. Error() redacts
// embedded URL userinfo so diagnostics/logs never expose camera credentials.
type CaptureError struct {
	Code string
	Err  error
}

// Error returns the stable code plus a credential-redacted diagnostic.
func (e *CaptureError) Error() string {
	if e == nil {
		return ""
	}
	if e.Err == nil {
		return e.Code
	}
	msg := redactText(e.Err.Error())
	if e.Code == "" {
		return msg
	}
	return e.Code + ": " + msg
}

// Unwrap exposes the underlying cause for errors.Is/errors.As without
// changing the redacted Error() surface.
func (e *CaptureError) Unwrap() error {
	if e == nil {
		return nil
	}
	return e.Err
}

// frameFetcher is implemented by single-shot HTTP sources (jpeg and
// onvif-snapshot) whose existing fetch method already performs one request.
type frameFetcher interface {
	fetch(ctx context.Context) (Frame, error)
}

// Capture acquires exactly one frame for ref and releases every source
// resource before returning. HTTP snapshot sources use their existing
// single-request fetch path so HTTP/JSON/image failures surface as
// structured errors instead of silently timing out; streaming sources reuse
// the Manager subscription/fan-out and release it immediately after the first
// frame or context cancellation, which stops ffmpeg/HTTP readers bound to
// one-shot capture.
func (m *Manager) Capture(ctx context.Context, ref ResolvedRef) (Frame, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	normalized, err := normalizeSourceRef(ref)
	if err != nil {
		return Frame{}, captureError(CaptureCodeSourceUnavailable, err)
	}
	if m == nil {
		return Frame{}, captureError(CaptureCodeSourceUnavailable, fmt.Errorf("frame manager is not configured"))
	}
	src, err := newSource(normalized, m.ffmpegCfg, m.log)
	if err != nil {
		return Frame{}, captureError(CaptureCodeSourceUnavailable, err)
	}
	if fetcher, ok := src.(frameFetcher); ok {
		f, err := fetcher.fetch(ctx)
		if err != nil {
			var ce *CaptureError
			if errors.As(err, &ce) {
				return Frame{}, ce
			}
			return Frame{}, captureTransportError(ctx, err)
		}
		return f, nil
	}
	sub, err := m.Subscribe(ctx, normalized)
	if err != nil {
		return Frame{}, captureError(CaptureCodeSourceUnavailable, err)
	}
	defer sub.Release()
	select {
	case f, ok := <-sub.C:
		if !ok {
			return Frame{}, captureError(CaptureCodeSourceUnavailable, fmt.Errorf("source closed before delivering a frame"))
		}
		return f, nil
	case <-ctx.Done():
		return Frame{}, captureContextError(ctx.Err())
	}
}

func captureError(code string, err error) *CaptureError {
	return &CaptureError{Code: code, Err: err}
}

// captureContextError maps a context termination to the stable capture codes.
func captureContextError(err error) *CaptureError {
	switch {
	case errors.Is(err, context.DeadlineExceeded):
		return captureError(CaptureCodeTimeout, err)
	case errors.Is(err, context.Canceled):
		return captureError(CaptureCodeCanceled, err)
	case err != nil:
		return captureError(CaptureCodeSourceUnavailable, err)
	default:
		return captureError(CaptureCodeSourceUnavailable, fmt.Errorf("capture context ended"))
	}
}

// captureTransportError classifies HTTP/network/context failures while
// preserving already structured source errors.
func captureTransportError(ctx context.Context, err error) error {
	if err == nil {
		return nil
	}
	var ce *CaptureError
	if errors.As(err, &ce) {
		return ce
	}
	if ctx != nil {
		switch {
		case errors.Is(ctx.Err(), context.Canceled):
			return captureError(CaptureCodeCanceled, err)
		case errors.Is(ctx.Err(), context.DeadlineExceeded):
			return captureError(CaptureCodeTimeout, err)
		}
	}
	if errors.Is(err, context.Canceled) {
		return captureError(CaptureCodeCanceled, err)
	}
	if errors.Is(err, context.DeadlineExceeded) {
		return captureError(CaptureCodeTimeout, err)
	}
	var netErr net.Error
	if errors.As(err, &netErr) && netErr.Timeout() {
		return captureError(CaptureCodeTimeout, err)
	}
	return captureError(CaptureCodeSourceUnavailable, err)
}
