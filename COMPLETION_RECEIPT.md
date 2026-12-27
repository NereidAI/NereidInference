PRODUCT: NereidInference
START_COMMIT / BRANCH: 806352a (detached HEAD at prompt-authoring time)
START_WORKTREE_STATUS: working tree has capture-only implementation present (modified files + untracked capture-only files); clean baseline per §31 of the prompt
FILES_CHANGED:
  - internal/job/config.go: Added CaptureOnly bool config, mutual exclusivity with PipelineID/ModelID/ModelVersion, validation
  - internal/job/job.go: Added runCapture() method for capture-only loop, invokeCancelError for capture codes, capture-only path in job.run()
  - internal/job/capture.go: Added captureOnce(), capture request parsing (sensor_id, resolution, format, artifact_alias, correlation), capture metadata struct, error normalization, Manager.captureOnce delegates to frame source
  - internal/job/capture_test.go: Tests for capture-only invoke, cancel/stop cleanup, format/resolution error codes, metadata fields, correlation, publish filtering
  - internal/frame/capture.go: CaptureError codes (source-unavailable, timeout, canceled, non-image, oversized-frame, invalid-snapshot-envelope, request-invalid, format-unsupported, resolution-unsupported), frameFetcher interface, Manager.Capture one-shot method
  - internal/frame/capture_test.go: Tests for JPEG one-shot success, errors (non-200, invalid image, oversized, timeout, canceled), ONVIF snapshot one-shot, stream release on timeout, RTSP reuse
  - internal/job/publish.go: hasBusinessContent() captures CaptureOnly+FrameJPEG as business content, filterForPublish() respects CaptureOnly flag whitelist, housekeepingReadings includes FrameJPEGReading
  - internal/job/publish_test.go: Tests for filterForPublishCaptureOnlyModes (all/nonempty/none/whitelist), FrameJPEG as business content only in capture-only mode
  - internal/driver/capture_test.go: Driver-level capture invoke tests with fake HTTP responses
  - internal/driver/profiles_test.go: Profile test updates for capture-only device
  - cmd/res/profiles/device.inference.capture.yaml: Capture-only device profile (CaptureOnly: "true", SourceKind, SourceURL, SensorID, Trigger, CaptureTimeoutMs, PublishMode)
  - docs/2026-12-27-capture-only.md: Model-independent still capture design documenting activation, trigger payload, output readings, errors/limits, RTSP clip handoff, cross-repo handoffs
  - README.md: Updated with capture-only section and profile reference
  - cmd/res/devices/README.md: Capture-only device documentation

CONTRACTS_IMPLEMENTED:
  - Aligned with media.capture_still (00-contract.md §4.2) and Artifact v1 (00-contract.md §9) fields
  - capture-only emits FrameJPEG (binary, image/jpeg) + CaptureMetadataJSON (bounded JSON, no image bytes)
  - Error codes map to stable CaptureCode constants per §5 of 00-contract.md
  - Correlation fields (sensor_id, resolution, format, artifact_alias, correlation) pass through to metadata
  - PublishMode filtering (all/nonempty/none + PublishReadings whitelist) works per capture-only config

CAPTURE_MODE_AND_BINARY_EVENT:
  - Model-independent still capture: Trigger write -> captureOnce -> resolveRefContext (no model catalog/decoder/backend) -> Frame source one-shot -> jpegBytes -> SHA-256/size metadata -> emit FrameJPEG (binary) + CaptureMetadataJSON (string) + InferLatencyMs (float64)
  - Capture-only is mutually exclusive with PipelineID/ModelID/ModelVersion; SourceKind: jpeg|onvif-snapshot|rtsp|rtsp-udp|onvif-camera|mpjpeg
  - SensorID falls back to SourceDevice -> EdgeX device name
  - CaptureTimeoutMs bounds the one-shot acquisition (default 10000ms)
  - Trigger payload JSON: {sensor_id, resolution, format: "jpeg", artifact_alias, correlation}
  - FrameJPEG never base64-encoded; always EdgeX Binary reading value type
  - CaptureMetadataJSON bounded size (<2KB), no base64 image bytes, fields: kind, content_type, size_bytes, sha256, captured_at, device_id, sensor_id, source_kind, source_device, artifact_alias, correlation
  - EmitFrame inference-only setting has no effect in capture-only mode; FrameJPEG always produced subject to publish filtering
  - PublishMode: all emits all readings; nonempty uses hasBusinessContent which treats non-empty FrameJPEG as content; none suppresses bus emission
  - PublishReadings whitelist can include FrameJPEG and/or CaptureMetadataJSON
  - Context cancellation and Job.Stop clean up source resources (release subscription, cancel HTTP request)

TESTS_RUN_AND_RESULT:
  - All frame package tests pass (7 test functions, coverage 74.0%)
  - All job package tests pass (30+ test functions, coverage 71.6%)
  - Specific capture-only tests:
    - TestCaptureOnlyInvokeWithoutModelPath: invoke without model catalog/backend -> FrameJPEG + CaptureMetadataJSON emitted correctly
    - TestCaptureOnlyCancelAndStopCleanup: context cancel and Job.Stop both return CaptureCodeCanceled and release resources
    - TestInferenceEmitFrameGateUnchanged: EmitFrame true/false gate unchanged for inference jobs; no capture-only metadata in inference path
    - TestFilterForPublishCaptureOnlyModes: all/nonempty/none/whitelist modes work correctly for capture-only readings
    - TestFromPropertiesCaptureOnly: config validation with CaptureOnly:true
  - Frame source tests: JPEG one-shot success/errors, ONVIF snapshot one-shot, RTSP one-shot with cleanup
  -go vet: 0 issues
  -gofmt: no files to reformat

MAKE_TEST_RESULT:
  - `make test` passes fully: `go test ./...` all packages green, `go vet ./...` 0 issues, `gofmt -l` nil, `./bin/test-attribution-txt.sh` passes
  - Full test suite: 15+ packages pass, including internal/frame, internal/job, internal/driver, internal/publish

NOT_IMPLEMENTED_OR_DEFERRED (per prompt §7-8 out of scope):
  - NereidAgent Mission storage, confirmation tokens, Sage policy, outbox replay
  - NereidEdge media-marker or forwarding changes
  - NereidLink blob storage, signed URLs, chunked/resumable upload APIs
  - NereidRobot Nav2, Zenoh, docking, robot-side media producer changes
  - NereidPilot/Fleet capability registry or allocation changes
  - Patrol-specific capture workflows, report templates, routes, scheduling
  - New model server, inference backend, or cloud-model dependency
  - Large video transcoding/storage inside EdgeX device service
  - RTSP clip recording/clip hook (documented in §4.5 and handoff notes as upstream concern)

CROSS_REPO_HANDOFFS:
  - **NereidAgent**: stable capability ID `media.capture_still`; device/profile `nereid-inference-capture` or equivalent CaptureOnly device; Trigger JSON payload as documented; treat FrameJPEG as binary media and CaptureMetadataJSON as sidecar; use CaptureTimeoutMs + small transport margin as command timeout; map stable error codes (capture-source-unavailable, capture-timeout, capture-canceled, capture-non-image, capture-oversized-frame, capture-invalid-snapshot-envelope, capture-request-invalid, capture-format-unsupported, capture-resolution-unsupported) to mission failures; do not expect model or model-ready state
  - **NereidRobot**: boundary between camera/ROS/robot-side media producers and NereidInference frame sources; avoid duplicate ownership for the same camera; if NereidInference owns a camera source, do not also open the same camera in the robot producer; hand off stills or clips through the generic media/artifact path instead of duplicating ownership
  - **NereidEdge**: exact binary reading/event name `FrameJPEG` is the existing Edge media marker; carry `CaptureMetadataJSON` alongside it so content type, size, hash, timestamp, identifiers, alias, and correlation are not lost; maximum captured frame size 32 MiB; a capture-only event may contain FrameJPEG, CaptureMetadataJSON, and InferLatencyMs
  - **NereidLink**: artifact manifest fields from capture metadata (content_type, size_bytes, sha256, captured_at, identifiers, artifact_alias, correlation) and receives the bytes from the binary event/blob path; Link owns artifact IDs, storage keys, signed URLs, and future chunked/resumable upload for video/rosbag clips; no upload API implemented here
  - **NereidPilot/Fleet**: capability snapshots should advertise `media.capture_still` with the `nereid-inference-capture` profile and supported source kinds (jpeg, onvif-snapshot, rtsp, rtsp-udp, onvif-camera, mpjpeg), optional sensor_id/resolution/format/artifact_alias/correlation request fields, JPEG-only still output, and the timeout range 1..600000 ms (default 10000); do not publish patrol-specific capability metadata

BLOCKERS_REQUIRING_OWNER_DECISION: none

SECRETS_OR_CREDENTIALS_ADDED: no

SIBLING_REPOSITORIES_MODIFIED: no