// Copyright (C) 2026 NereidAI
// SPDX-License-Identifier: Apache-2.0

package job

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/edgexfoundry/device-inference/internal/decode"
	"github.com/edgexfoundry/device-inference/internal/frame"
)

// Capture reading resource names. FrameJPEG stays the shared EdgeX media
// marker consumed by inference EmitFrame and NereidEdge; CaptureMetadataJSON
// carries bounded non-binary metadata for the same trigger.
const (
	FrameJPEGReading         = "FrameJPEG"
	CaptureMetadataReading   = "CaptureMetadataJSON"
	maxCapturePayloadBytes   = 64 * 1024
	maxCaptureCorrelationKey = 32
	maxCaptureCorrelationLen = 512
)

var (
	captureAliasPattern   = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$`)
	captureCorrKeyPattern = regexp.MustCompile(`^[A-Za-z][A-Za-z0-9_]{0,63}$`)
	captureResolutionRe   = regexp.MustCompile(`^([1-9][0-9]{0,4})x([1-9][0-9]{0,4})$`)
)

// captureRequest is the optional JSON object accepted as the Trigger write
// value for capture-only jobs. Empty/plain trigger tokens still capture with
// defaults; a malformed JSON object fails closed.
type captureRequest struct {
	SensorID      string            `json:"sensor_id"`
	Resolution    string            `json:"resolution"`
	Format        string            `json:"format"`
	ArtifactAlias string            `json:"artifact_alias"`
	Correlation   map[string]string `json:"correlation"`

	width  int
	height int
}

type captureMetadata struct {
	Kind          string            `json:"kind"`
	ContentType   string            `json:"content_type"`
	SizeBytes     int               `json:"size_bytes"`
	SHA256        string            `json:"sha256"`
	CapturedAt    string            `json:"captured_at"`
	DeviceID      string            `json:"device_id"`
	SensorID      string            `json:"sensor_id,omitempty"`
	SourceKind    string            `json:"source_kind,omitempty"`
	SourceDevice  string            `json:"source_device,omitempty"`
	ArtifactAlias string            `json:"artifact_alias,omitempty"`
	Correlation   map[string]string `json:"correlation,omitempty"`
}

// runCapture is the model-independent counterpart of run. It never touches
// the model catalog, decoders, backends, servables or readiness probes.
func (j *Job) runCapture() {
	if j.cfg.SourceKind == "none" || j.cfg.SourceKind == "" {
		j.stats.ForceState(StateFailed, ReasonConfigInvalid)
		j.deps.Log.Errorf("job %s CaptureOnly requires an image source", j.name)
		return
	}
	if j.deps.Frames == nil {
		j.stats.ForceState(StateFailed, ReasonConfigInvalid)
		j.deps.Log.Errorf("job %s CaptureOnly requires a frame manager", j.name)
		return
	}
	j.stats.ForceState(StateApplying, "")
	if j.cfg.Trigger == TriggerContinuous || j.cfg.Trigger == TriggerPeriodic {
		j.wg.Add(1)
		go j.watchdog()
	}

	var tickerC <-chan time.Time
	var ticker *time.Ticker
	switch j.cfg.Trigger {
	case TriggerContinuous:
		interval := time.Second / time.Duration(max1(j.cfg.FPS))
		if j.cfg.FPS <= 0 {
			interval = time.Second
		}
		ticker = time.NewTicker(interval)
		tickerC = ticker.C
	case TriggerPeriodic:
		d := time.Duration(j.cfg.PeriodMs) * time.Millisecond
		if d <= 0 {
			d = time.Second
		}
		ticker = time.NewTicker(d)
		tickerC = ticker.C
	}
	if ticker != nil {
		defer ticker.Stop()
	}

	for {
		select {
		case <-j.ctx.Done():
			return
		case req := <-j.invoke:
			rs, err := j.captureOnce(req.ctx, req.prompt)
			req.resp <- invokeResp{readings: rs, err: err}
		case <-tickerC:
			if _, err := j.captureOnce(j.ctx, ""); err != nil {
				j.deps.Log.Debugf("job %s capture: %v", j.name, err)
			}
		}
	}
}

// captureOnce acquires one frame, encodes/preserves JPEG bytes, computes
// SHA-256/size metadata, caches and emits FrameJPEG plus CaptureMetadataJSON
// exactly once per trigger, and releases the source before returning.
func (j *Job) captureOnce(callerCtx context.Context, payload string) ([]decode.Reading, error) {
	if callerCtx == nil {
		callerCtx = context.Background()
	}
	req, err := parseCaptureRequest(payload)
	if err != nil {
		j.stats.RecordAttempt()
		ce := captureErr(frame.CaptureCodeRequestInvalid, err)
		var typed *frame.CaptureError
		if errors.As(err, &typed) {
			ce = typed
		}
		j.stats.RecordError(ce.Code, j.cfg.ErrorThreshold)
		return nil, ce
	}
	timeout := time.Duration(j.cfg.CaptureTimeoutMs) * time.Millisecond
	if timeout <= 0 {
		timeout = time.Duration(DefaultCaptureTimeoutMs) * time.Millisecond
	}
	ctx, cancel := context.WithTimeout(callerCtx, timeout)
	defer cancel()
	if j.ctx != nil {
		stop := context.AfterFunc(j.ctx, cancel)
		defer stop()
	}

	j.stats.RecordAttempt()
	start := time.Now()
	ref, err := j.resolveRefContext(ctx)
	if err != nil {
		ce := normalizeCaptureErr(ctx, err)
		j.stats.RecordError(ce.Code, j.cfg.ErrorThreshold)
		return nil, ce
	}
	if j.deps.Frames == nil {
		ce := captureErr(frame.CaptureCodeSourceUnavailable, fmt.Errorf("frame manager is not configured"))
		j.stats.RecordError(ce.Code, j.cfg.ErrorThreshold)
		return nil, ce
	}
	fr, err := j.deps.Frames.Capture(ctx, ref)
	if err != nil {
		ce := normalizeCaptureErr(ctx, err)
		j.stats.RecordError(ce.Code, j.cfg.ErrorThreshold)
		return nil, ce
	}
	if req.Resolution != "" {
		wantW, wantH := req.width, req.height
		if fr.Width != wantW || fr.Height != wantH {
			ce := captureErr(frame.CaptureCodeResolutionUnsupported,
				fmt.Errorf("requested %dx%d but source supplied %dx%d", wantW, wantH, fr.Width, fr.Height))
			j.stats.RecordError(ce.Code, j.cfg.ErrorThreshold)
			return nil, ce
		}
	}
	jpegData, err := jpegBytes(&fr)
	if err != nil {
		ce := captureErr(frame.CaptureCodeNonImage, err)
		j.stats.RecordError(ce.Code, j.cfg.ErrorThreshold)
		return nil, ce
	}
	sum := sha256.Sum256(jpegData)
	capturedAt := fr.Time
	if capturedAt.IsZero() {
		capturedAt = time.Now()
	}
	sensorID := firstNonEmpty(req.SensorID, j.cfg.SensorID, j.cfg.SourceDevice, j.name)
	meta := captureMetadata{
		Kind:          "image",
		ContentType:   "image/jpeg",
		SizeBytes:     len(jpegData),
		SHA256:        hex.EncodeToString(sum[:]),
		CapturedAt:    capturedAt.UTC().Format(time.RFC3339Nano),
		DeviceID:      j.name,
		SensorID:      sensorID,
		SourceKind:    j.cfg.SourceKind,
		SourceDevice:  j.cfg.SourceDevice,
		ArtifactAlias: req.ArtifactAlias,
		Correlation:   req.Correlation,
	}
	metaJSON, err := json.Marshal(meta)
	if err != nil {
		ce := captureErr(frame.CaptureCodeRequestInvalid, fmt.Errorf("marshal capture metadata: %w", err))
		j.stats.RecordError(ce.Code, j.cfg.ErrorThreshold)
		return nil, ce
	}
	latency := float64(time.Since(start).Microseconds()) / 1000.0
	readings := []decode.Reading{
		{Name: FrameJPEGReading, Type: "binary", Value: jpegData},
		{Name: CaptureMetadataReading, Type: "string", Value: string(metaJSON)},
		{Name: "InferLatencyMs", Type: "float64", Value: latency},
	}
	j.stats.RecordSuccess(latency)
	j.cacheReadings(readings)
	if j.deps.Emitter != nil {
		if published := j.filterForPublish(readings); len(published) > 0 {
			j.deps.Emitter.Emit(j.ctx, j.name, published, time.Now().UnixNano())
		}
	}
	return readings, nil
}

func parseCaptureRequest(payload string) (captureRequest, error) {
	trimmed := strings.TrimSpace(payload)
	if trimmed == "" || !strings.HasPrefix(trimmed, "{") {
		// Preserve the common plain Trigger token style (for example "run")
		// while structured metadata is only parsed from JSON objects.
		return captureRequest{}, nil
	}
	if len(trimmed) > maxCapturePayloadBytes {
		return captureRequest{}, captureErr(frame.CaptureCodeRequestInvalid,
			fmt.Errorf("trigger payload exceeds %d bytes", maxCapturePayloadBytes))
	}
	dec := json.NewDecoder(strings.NewReader(trimmed))
	dec.DisallowUnknownFields()
	var req captureRequest
	if err := dec.Decode(&req); err != nil {
		return captureRequest{}, captureErr(frame.CaptureCodeRequestInvalid,
			fmt.Errorf("decode trigger payload: %w", err))
	}
	if err := dec.Decode(&struct{}{}); !errors.Is(err, io.EOF) {
		return captureRequest{}, captureErr(frame.CaptureCodeRequestInvalid,
			fmt.Errorf("trigger payload must contain exactly one JSON object"))
	}
	req.SensorID = strings.TrimSpace(req.SensorID)
	if req.SensorID != "" && !sensorIDPattern.MatchString(req.SensorID) {
		return captureRequest{}, captureErr(frame.CaptureCodeRequestInvalid, fmt.Errorf("invalid sensor_id %q", req.SensorID))
	}
	req.Format = strings.ToLower(strings.TrimSpace(req.Format))
	if req.Format != "" && req.Format != "jpeg" {
		return captureRequest{}, captureErr(frame.CaptureCodeFormatUnsupported,
			fmt.Errorf("unsupported format %q; still capture emits image/jpeg", req.Format))
	}
	req.ArtifactAlias = strings.TrimSpace(req.ArtifactAlias)
	if req.ArtifactAlias != "" &&
		(!captureAliasPattern.MatchString(req.ArtifactAlias) || strings.Contains(req.ArtifactAlias, "..")) {
		return captureRequest{}, captureErr(frame.CaptureCodeRequestInvalid, fmt.Errorf("invalid artifact_alias %q", req.ArtifactAlias))
	}
	req.Resolution = strings.ToLower(strings.TrimSpace(req.Resolution))
	if req.Resolution != "" {
		match := captureResolutionRe.FindStringSubmatch(req.Resolution)
		if match == nil {
			return captureRequest{}, captureErr(frame.CaptureCodeRequestInvalid,
				fmt.Errorf("invalid resolution %q; expected WIDTHxHEIGHT", req.Resolution))
		}
		req.width, _ = strconv.Atoi(match[1])
		req.height, _ = strconv.Atoi(match[2])
	}
	if len(req.Correlation) > maxCaptureCorrelationKey {
		return captureRequest{}, captureErr(frame.CaptureCodeRequestInvalid,
			fmt.Errorf("correlation has %d fields; maximum is %d", len(req.Correlation), maxCaptureCorrelationKey))
	}
	for key, value := range req.Correlation {
		if !captureCorrKeyPattern.MatchString(key) {
			return captureRequest{}, captureErr(frame.CaptureCodeRequestInvalid, fmt.Errorf("invalid correlation key %q", key))
		}
		if len(value) > maxCaptureCorrelationLen {
			return captureRequest{}, captureErr(frame.CaptureCodeRequestInvalid,
				fmt.Errorf("correlation value for %q exceeds %d bytes", key, maxCaptureCorrelationLen))
		}
	}
	return req, nil
}

func normalizeCaptureErr(ctx context.Context, err error) *frame.CaptureError {
	var ce *frame.CaptureError
	if errors.As(err, &ce) {
		return ce
	}
	if ctx != nil {
		switch {
		case errors.Is(ctx.Err(), context.Canceled):
			return captureErr(frame.CaptureCodeCanceled, err)
		case errors.Is(ctx.Err(), context.DeadlineExceeded):
			return captureErr(frame.CaptureCodeTimeout, err)
		}
	}
	return captureErr(frame.CaptureCodeSourceUnavailable, err)
}

func captureErr(code string, err error) *frame.CaptureError {
	return &frame.CaptureError{Code: code, Err: err}
}
