// Copyright (C) 2026 NereidAI
// SPDX-License-Identifier: Apache-2.0

package driver

import (
	"bytes"
	"context"
	"encoding/json"
	"image"
	"image/color"
	"image/jpeg"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	dsModels "github.com/edgexfoundry/device-sdk-go/v4/pkg/models"
	"github.com/edgexfoundry/go-mod-core-contracts/v4/clients/logger"
	"github.com/edgexfoundry/go-mod-core-contracts/v4/common"
	"github.com/edgexfoundry/go-mod-core-contracts/v4/models"

	"github.com/edgexfoundry/device-inference/internal/decode"
	"github.com/edgexfoundry/device-inference/internal/frame"
	"github.com/edgexfoundry/device-inference/internal/job"
)

type driverRecordingEmitter struct {
	mu     sync.Mutex
	events [][]decode.Reading
}

func (e *driverRecordingEmitter) Emit(_ context.Context, _ string, readings []decode.Reading, _ int64) {
	e.mu.Lock()
	e.events = append(e.events, append([]decode.Reading(nil), readings...))
	e.mu.Unlock()
}

func (e *driverRecordingEmitter) count() int {
	e.mu.Lock()
	defer e.mu.Unlock()
	return len(e.events)
}

func (e *driverRecordingEmitter) last() []decode.Reading {
	e.mu.Lock()
	defer e.mu.Unlock()
	if len(e.events) == 0 {
		return nil
	}
	return append([]decode.Reading(nil), e.events[len(e.events)-1]...)
}

func driverTestJPEG(t *testing.T) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, 2, 1))
	img.SetRGBA(0, 0, color.RGBA{R: 200, G: 100, B: 50, A: 255})
	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, img, &jpeg.Options{Quality: 85}); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func TestCaptureOnlyTriggerWriteThroughDriver(t *testing.T) {
	raw := driverTestJPEG(t)
	camera := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "image/jpeg")
		_, _ = w.Write(raw)
	}))
	defer camera.Close()

	const deviceName = "capture-job-01"
	frames, err := frame.NewManager(frame.DefaultFFmpegConfig(), nil)
	if err != nil {
		t.Fatal(err)
	}
	defer frames.StopAll()
	emitter := &driverRecordingEmitter{}
	lc := logger.NewMockClient()
	cfg, err := job.FromProperties(map[string]any{
		"CaptureOnly":      "true",
		"SourceKind":       "jpeg",
		"SourceURL":        camera.URL,
		"SensorID":         "camera-01",
		"Trigger":          "command",
		"CaptureTimeoutMs": "2000",
	})
	if err != nil {
		t.Fatal(err)
	}
	protocols := map[string]models.ProtocolProperties{"Inference": {
		"CaptureOnly": "true", "SourceKind": "jpeg", "SourceURL": camera.URL,
		"SensorID": "camera-01", "Trigger": "command", "CaptureTimeoutMs": "2000",
	}}
	d := &InferenceDriver{lc: lc, jobs: map[string]*jobState{}}
	device := models.Device{Name: deviceName, ProfileName: "nereid-inference-capture", Protocols: protocols}
	if err := d.ValidateDevice(device); err != nil {
		t.Fatalf("capture-only device must validate without a model or pipeline: %v", err)
	}
	j := job.New(deviceName, cfg, job.Deps{
		Frames:  frames,
		Emitter: emitter,
		Log:     lc,
		JSONCap: 1 << 20,
	})
	j.Start()
	defer j.Stop()
	d.jobs[deviceName] = &jobState{name: deviceName, cfg: cfg, job: j}

	req := dsModels.CommandRequest{DeviceResourceName: "Trigger", Type: common.ValueTypeString}
	param, err := dsModels.NewCommandValue("Trigger", common.ValueTypeString,
		`{"artifact_alias":"evidence-01","correlation":{"mission_id":"m-1","step_id":"s-2"}}`)
	if err != nil {
		t.Fatal(err)
	}
	if err := d.HandleWriteCommands(deviceName, protocols, []dsModels.CommandRequest{req}, []*dsModels.CommandValue{param}); err != nil {
		t.Fatal(err)
	}
	if emitter.count() != 1 {
		t.Fatalf("driver Trigger write emitted %d events, want 1", emitter.count())
	}
	readings := emitter.last()
	var gotFrame []byte
	var gotMeta map[string]any
	for _, r := range readings {
		switch r.Name {
		case job.FrameJPEGReading:
			gotFrame, _ = r.Value.([]byte)
		case job.CaptureMetadataReading:
			raw, _ := r.Value.(string)
			if err := json.Unmarshal([]byte(raw), &gotMeta); err != nil {
				t.Fatal(err)
			}
		}
	}
	if !bytes.Equal(gotFrame, raw) {
		t.Fatal("driver event did not carry captured binary FrameJPEG bytes")
	}
	if gotMeta["content_type"] != "image/jpeg" || gotMeta["artifact_alias"] != "evidence-01" {
		t.Fatalf("unexpected capture metadata: %v", gotMeta)
	}
	corr, _ := gotMeta["correlation"].(map[string]any)
	if corr["mission_id"] != "m-1" || corr["step_id"] != "s-2" {
		t.Fatalf("correlation did not travel through driver write: %v", gotMeta)
	}
	metaRaw, _ := json.Marshal(gotMeta)
	if strings.Contains(string(metaRaw), "base64") {
		t.Fatal("metadata must not carry image bytes")
	}

	// The same write path returns structured source errors.
	bad := &InferenceDriver{lc: lc, jobs: d.jobs}
	badCamera := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
	}))
	defer badCamera.Close()
	badCfg, err := job.FromProperties(map[string]any{
		"CaptureOnly": "true", "SourceKind": "jpeg", "SourceURL": badCamera.URL,
		"Trigger": "command", "CaptureTimeoutMs": "2000",
	})
	if err != nil {
		t.Fatal(err)
	}
	badJob := job.New("capture-bad", badCfg, job.Deps{
		Frames: frames, Emitter: emitter, Log: lc, JSONCap: 1 << 20,
	})
	badJob.Start()
	defer badJob.Stop()
	bad.jobs["capture-bad"] = &jobState{name: "capture-bad", cfg: badCfg, job: badJob}
	badParam, _ := dsModels.NewCommandValue("Trigger", common.ValueTypeString, "")
	err = bad.HandleWriteCommands("capture-bad", nil, []dsModels.CommandRequest{req}, []*dsModels.CommandValue{badParam})
	if err == nil || !strings.Contains(err.Error(), frame.CaptureCodeSourceUnavailable) {
		t.Fatalf("capture source failure = %v, want structured %s", err, frame.CaptureCodeSourceUnavailable)
	}
}
