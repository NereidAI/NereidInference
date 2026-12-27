// Copyright (C) 2026 NereidAI
// SPDX-License-Identifier: Apache-2.0

package job

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"image"
	"image/color"
	"image/jpeg"
	"net"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/edgexfoundry/device-inference/internal/decode"
	"github.com/edgexfoundry/device-inference/internal/frame"
	"github.com/edgexfoundry/device-inference/internal/infer"
	pb "github.com/edgexfoundry/device-inference/internal/infer/kserve/grpcv2"
	"github.com/edgexfoundry/device-inference/internal/modelcatalog"
	"google.golang.org/grpc"
)

func captureTestJPEG(t *testing.T, width, height int) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, width, height))
	for i := 0; i < width*height; i++ {
		img.SetRGBA(i%width, i/width, color.RGBA{R: 200, G: 100, B: 50, A: 255})
	}
	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, img, &jpeg.Options{Quality: 90}); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func jobCaptureCode(t *testing.T, err error) string {
	t.Helper()
	if err == nil {
		t.Fatal("expected capture error, got nil")
	}
	var ce *frame.CaptureError
	if !errors.As(err, &ce) {
		t.Fatalf("error %v (%T) is not *frame.CaptureError", err, err)
	}
	return ce.Code
}

func TestFromPropertiesCaptureOnly(t *testing.T) {
	cfg, err := FromProperties(map[string]any{
		"CaptureOnly": "true",
		"SourceKind":  "jpeg",
		"SourceURL":   "http://camera-host/snapshot.jpg",
		"SensorID":    "camera-01",
		"Trigger":     "command",
	})
	if err != nil {
		t.Fatal(err)
	}
	if !cfg.CaptureOnly || cfg.SensorID != "camera-01" || cfg.CaptureTimeoutMs != DefaultCaptureTimeoutMs {
		t.Fatalf("unexpected capture config: %+v", cfg)
	}
	if cfg.CaptureTimeoutMs != 10000 {
		t.Fatalf("default CaptureTimeoutMs = %d, want 10000", cfg.CaptureTimeoutMs)
	}
	implicit, err := FromProperties(map[string]any{
		"CaptureOnly": "true",
		"SourceKind":  "jpeg",
		"SourceURL":   "http://camera-host/snapshot.jpg",
	})
	if err != nil {
		t.Fatal(err)
	}
	if implicit.Trigger != TriggerCommand {
		t.Fatalf("capture-only default Trigger = %q, want %q", implicit.Trigger, TriggerCommand)
	}
	explicit, err := FromProperties(map[string]any{
		"CaptureOnly": "true",
		"SourceKind":  "jpeg",
		"SourceURL":   "http://camera-host/snapshot.jpg",
		"Trigger":     TriggerPeriodic,
	})
	if err != nil {
		t.Fatal(err)
	}
	if explicit.Trigger != TriggerPeriodic {
		t.Fatalf("explicit capture Trigger = %q, want %q", explicit.Trigger, TriggerPeriodic)
	}
	if _, err := FromProperties(map[string]any{
		"CaptureOnly":      "true",
		"SourceKind":       "jpeg",
		"SourceURL":        "http://camera-host/snapshot.jpg",
		"CaptureTimeoutMs": "2500",
	}); err != nil {
		t.Fatal(err)
	}
	for name, props := range map[string]map[string]any{
		"model-selection": {
			"CaptureOnly": "true", "ModelID": "m", "SourceKind": "jpeg",
			"SourceURL": "http://camera/snap",
		},
		"pipeline-selection": {
			"CaptureOnly": "true", "PipelineId": "face", "SourceKind": "jpeg",
			"SourceURL": "http://camera/snap",
		},
		"source-none": {
			"CaptureOnly": "true", "SourceKind": "none",
		},
		"bad-sensor-id": {
			"CaptureOnly": "true", "SourceKind": "jpeg",
			"SourceURL": "http://camera/snap", "SensorID": "bad camera",
		},
		"timeout-negative": {
			"CaptureOnly": "true", "SourceKind": "jpeg",
			"SourceURL": "http://camera/snap", "CaptureTimeoutMs": "-1",
		},
		"inference-missing-model": {
			"SourceKind": "jpeg", "SourceURL": "http://camera/snap",
		},
	} {
		t.Run(name, func(t *testing.T) {
			if _, err := FromProperties(props); err == nil {
				t.Fatalf("expected validation error for %v", props)
			}
		})
	}
}

func TestCaptureOnlyInvokeWithoutModelPath(t *testing.T) {
	raw := captureTestJPEG(t, 4, 2)
	camera := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "image/jpeg")
		_, _ = w.Write(raw)
	}))
	defer camera.Close()

	frames := mustNewManager(t)
	emitter := &recordingEmitter{}
	j := New("capture-device", Config{
		CaptureOnly:      true,
		SourceKind:       "jpeg",
		SourceURL:        camera.URL,
		SensorID:         "camera-default",
		Trigger:          TriggerCommand,
		CaptureTimeoutMs: 2000,
		PublishMode:      PublishAll,
	}, Deps{
		Frames:  frames,
		Emitter: emitter,
		Log:     testLogger{t: t},
		JSONCap: 1 << 20,
	})
	j.Start()
	defer j.Stop()

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	readings, err := j.Invoke(ctx, "")
	if err != nil {
		t.Fatal(err)
	}
	var frameData []byte
	var metadataRaw string
	var frameCount int
	for _, r := range readings {
		switch r.Name {
		case FrameJPEGReading:
			frameCount++
			data, ok := r.Value.([]byte)
			if !ok || len(data) == 0 {
				t.Fatalf("FrameJPEG must be non-empty binary bytes, got %T %v", r.Value, r.Value)
			}
			frameData = data
		case CaptureMetadataReading:
			metadataRaw, _ = r.Value.(string)
		}
	}
	if frameCount != 1 || !bytes.Equal(frameData, raw) {
		t.Fatalf("FrameJPEG count=%d bytesMatch=%v", frameCount, bytes.Equal(frameData, raw))
	}
	meta := map[string]any{}
	if err := json.Unmarshal([]byte(metadataRaw), &meta); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(frameData)
	for key, want := range map[string]any{
		"content_type": "image/jpeg",
		"size_bytes":   float64(len(frameData)),
		"sha256":       hex.EncodeToString(sum[:]),
		"device_id":    "capture-device",
		"sensor_id":    "camera-default",
		"source_kind":  "jpeg",
		"kind":         "image",
	} {
		if got := meta[key]; got != want {
			t.Errorf("metadata %s = %#v, want %#v", key, got, want)
		}
	}
	if meta["captured_at"] == "" {
		t.Fatal("metadata missing captured_at")
	}
	if strings.Contains(metadataRaw, "base64") || len(metadataRaw) > 2048 {
		t.Fatalf("capture metadata is not bounded/non-binary: len=%d", len(metadataRaw))
	}

	events := emitter.snapshot()
	if len(events) != 1 {
		t.Fatalf("emitted %d events after one trigger, want 1", len(events))
	}
	if events[0].device != "capture-device" {
		t.Fatalf("emitted device = %q", events[0].device)
	}
	var emittedFrames int
	for _, r := range events[0].readings {
		if r.Name == FrameJPEGReading {
			emittedFrames++
		}
	}
	if emittedFrames != 1 {
		t.Fatalf("event contained %d FrameJPEG readings, want exactly 1", emittedFrames)
	}
	if got, ok := j.LastValue(FrameJPEGReading); !ok || !bytes.Equal(got.([]byte), raw) {
		t.Fatal("FrameJPEG was not cached for read commands")
	}
	if snap := j.StatsSnapshot(); snap["State"] != StateApplying || snap["SuccessTotal"] != int64(1) {
		t.Fatalf("unexpected stats after capture: %v", snap)
	}

	// Structured trigger metadata travels in CaptureMetadataJSON and the
	// request's matching source-native resolution is accepted.
	payload := `{"sensor_id":"camera-request","resolution":"4x2","format":"jpeg","artifact_alias":"evidence-01",` +
		`"correlation":{"mission_id":"m-1","step_id":"s-1","run_id":"r-1"}}`
	readings, err = j.Invoke(ctx, payload)
	if err != nil {
		t.Fatal(err)
	}
	var secondMeta captureMetadata
	for _, r := range readings {
		if r.Name == CaptureMetadataReading {
			value, _ := r.Value.(string)
			if err := json.Unmarshal([]byte(value), &secondMeta); err != nil {
				t.Fatal(err)
			}
		}
	}
	if secondMeta.SensorID != "camera-request" || secondMeta.ArtifactAlias != "evidence-01" ||
		secondMeta.Correlation["mission_id"] != "m-1" || secondMeta.Correlation["step_id"] != "s-1" ||
		secondMeta.Correlation["run_id"] != "r-1" {
		t.Fatalf("unexpected structured capture metadata: %+v", secondMeta)
	}
	if len(emitter.snapshot()) != 2 {
		t.Fatalf("expected exactly one emission per trigger, got %d", len(emitter.snapshot()))
	}

	for name, tc := range map[string]struct {
		payload string
		code    string
	}{
		"format-png": {
			payload: `{"format":"png"}`,
			code:    frame.CaptureCodeFormatUnsupported,
		},
		"resolution-mismatch": {
			payload: `{"resolution":"8x8"}`,
			code:    frame.CaptureCodeResolutionUnsupported,
		},
		"malformed-json": {
			payload: `{`,
			code:    frame.CaptureCodeRequestInvalid,
		},
		"unknown-field": {
			payload: `{"model_id":"forbidden"}`,
			code:    frame.CaptureCodeRequestInvalid,
		},
		"bad-correlation": {
			payload: `{"correlation":{"mission_id":5}}`,
			code:    frame.CaptureCodeRequestInvalid,
		},
	} {
		t.Run(name, func(t *testing.T) {
			_, err := j.Invoke(ctx, tc.payload)
			if got := jobCaptureCode(t, err); got != tc.code {
				t.Fatalf("code = %q, want %q", got, tc.code)
			}
		})
	}
	if got := len(emitter.snapshot()); got != 2 {
		t.Fatalf("failed capture requests emitted extra events: %d", got)
	}
}

func TestCaptureOnlyCancelAndStopCleanup(t *testing.T) {
	t.Run("caller-context-cancel", func(t *testing.T) {
		started := make(chan struct{})
		handlerDone := make(chan struct{})
		camera := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			close(started)
			<-r.Context().Done()
			close(handlerDone)
		}))
		defer camera.Close()

		j := New("capture-cancel", Config{
			CaptureOnly: true, SourceKind: "jpeg", SourceURL: camera.URL,
			Trigger: TriggerCommand, CaptureTimeoutMs: 5000,
		}, Deps{Frames: mustNewManager(t), Log: testLogger{t: t}})
		j.Start()
		defer j.Stop()

		ctx, cancel := context.WithCancel(context.Background())
		go func() {
			<-started
			cancel()
		}()
		_, err := j.Invoke(ctx, "")
		if got := jobCaptureCode(t, err); got != frame.CaptureCodeCanceled {
			t.Fatalf("code = %q, want %q", got, frame.CaptureCodeCanceled)
		}
		select {
		case <-handlerDone:
		case <-time.After(2 * time.Second):
			t.Fatal("camera request was not canceled")
		}
		if snap := j.StatsSnapshot(); snap["LastError"] != frame.CaptureCodeCanceled {
			t.Fatalf("LastError = %v, want %s", snap["LastError"], frame.CaptureCodeCanceled)
		}
	})

	t.Run("job-stop", func(t *testing.T) {
		started := make(chan struct{})
		handlerDone := make(chan struct{})
		camera := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			select {
			case <-started:
			default:
				close(started)
			}
			<-r.Context().Done()
			select {
			case <-handlerDone:
			default:
				close(handlerDone)
			}
		}))
		defer camera.Close()

		j := New("capture-stop", Config{
			CaptureOnly: true, SourceKind: "jpeg", SourceURL: camera.URL,
			Trigger: TriggerCommand, CaptureTimeoutMs: 5000,
		}, Deps{Frames: mustNewManager(t), Log: testLogger{t: t}})
		j.Start()
		errCh := make(chan error, 1)
		go func() {
			_, err := j.Invoke(context.Background(), "")
			errCh <- err
		}()
		select {
		case <-started:
		case <-time.After(2 * time.Second):
			t.Fatal("capture did not reach camera")
		}
		j.Stop()
		select {
		case err := <-errCh:
			if got := jobCaptureCode(t, err); got != frame.CaptureCodeCanceled {
				t.Fatalf("code = %q, want %q", got, frame.CaptureCodeCanceled)
			}
		case <-time.After(2 * time.Second):
			t.Fatal("Invoke did not return after Stop")
		}
		select {
		case <-handlerDone:
		case <-time.After(2 * time.Second):
			t.Fatal("camera request was not canceled by Stop")
		}
	})
}

func TestInferenceEmitFrameGateUnchanged(t *testing.T) {
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	grpcServer := grpc.NewServer()
	pb.RegisterGRPCInferenceServiceServer(grpcServer, &fakeKServeServer{t: t})
	go func() { _ = grpcServer.Serve(listener) }()
	defer grpcServer.Stop()

	raw := captureTestJPEG(t, 10, 10)
	camera := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "image/jpeg")
		_, _ = w.Write(raw)
	}))
	defer camera.Close()
	root, inbox := t.TempDir(), t.TempDir()
	writeVisionPackage(t, filepath.Join(inbox, "vision.tar.gz"), "external")
	catalog, err := modelcatalog.New(modelcatalog.Config{Root: root, InboxEnabled: true, InboxDir: inbox})
	if err != nil {
		t.Fatal(err)
	}
	if err := catalog.Start(); err != nil {
		t.Fatal(err)
	}
	defer catalog.Stop()

	for _, emit := range []bool{false, true} {
		name := "emit-frame-off"
		if emit {
			name = "emit-frame-on"
		}
		t.Run(name, func(t *testing.T) {
			j := New("inference-"+name, Config{
				ModelID: "test-detect", ModelVersion: "1.0.0",
				SourceKind: "jpeg", SourceURL: camera.URL,
				Trigger: TriggerCommand, Endpoint: listener.Addr().String(),
				MaxInferMs: 5000, EmitFrame: emit,
			}, Deps{
				Catalog: catalog, Frames: mustNewManager(t),
				Backends: infer.NewRegistry("", nil), Decoders: decode.NewRegistry(),
				Log: testLogger{t: t}, JSONCap: 1 << 20, FrameTTLFactor: 2,
			})
			j.Start()
			defer j.Stop()
			ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
			defer cancel()
			readings, err := j.Invoke(ctx, "")
			if err != nil {
				t.Fatal(err)
			}
			var frames int
			for _, r := range readings {
				if r.Name == FrameJPEGReading {
					frames++
				}
				if r.Name == CaptureMetadataReading {
					t.Fatal("inference job emitted capture-only metadata")
				}
			}
			want := 0
			if emit {
				want = 1
			}
			if frames != want {
				t.Fatalf("FrameJPEG readings = %d, want %d", frames, want)
			}
		})
	}
}
