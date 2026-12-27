<!-- Copyright (C) 2026 NereidAI; SPDX-License-Identifier: Apache-2.0 -->

# Model-independent still capture (`CaptureOnly`)

NereidInference can capture one JPEG still per `Trigger` write without
resolving a model, decoder, servable, backend, or model-server lease. The path
is generic: it is not tied to patrol workflows, sites, or a specific camera
model. Existing inference jobs are unchanged when `CaptureOnly` is false or
omitted.

## Activation and configuration

Use device profile `nereid-inference-capture` and set `CaptureOnly: "true"` in
the device `Inference` protocol properties:

```yaml
protocols:
  Inference:
    CaptureOnly: "true"
    SourceKind: jpeg              # jpeg | onvif-snapshot | rtsp | rtsp-udp | onvif-camera | mpjpeg
    SourceURL: "http://camera-host/snapshot.jpg"
    CaptureTimeoutMs: "10000"     # optional; default 10000, allowed 1..600000
    SensorID: camera-01           # optional metadata identifier
    Trigger: command              # default for CaptureOnly; periodic/continuous also supported
    PublishMode: all              # all | nonempty | none
    # PublishReadings: "FrameJPEG,CaptureMetadataJSON"
```

`CaptureOnly` is mutually exclusive with `PipelineId`, `ModelID`, and
`ModelVersion`; rejected combinations fail device admission. `SourceKind: none`
is rejected. Source fields and secret patterns are unchanged from inference
jobs:

- `jpeg`: direct HTTP GET returning a JPEG (`SourceURL` required).
- `onvif-snapshot`: EdgeX `device-onvif-camera` Snapshot command through
  `SourceDevice`; the camera service owns ONVIF/HTTP authentication.
- `rtsp`, `rtsp-udp`, `onvif-camera`, `mpjpeg`: reuse the existing frame
  manager subscription and release it immediately after one frame.
- `SourceURL` credentials are redacted from errors and logs. Prefer
  `SecretName` or the federated ONVIF source over embedded credentials.

Optional `SensorID` and `CaptureTimeoutMs` are only used by capture metadata
and the one-shot acquisition timeout.

## Trigger payload and output

Write the `Trigger` resource with an empty/plain value or an optional JSON
object:

```json
{
  "sensor_id": "camera-01",
  "resolution": "1920x1080",
  "format": "jpeg",
  "artifact_alias": "evidence-01",
  "correlation": {"mission_id": "m-1", "step_id": "s-2"}
}
```

- `format` is optional; only `jpeg` is accepted because still output is JPEG.
- `resolution` is `WIDTHxHEIGHT` and must match the source-native geometry.
  No resampling is performed.
- `artifact_alias` is an optional caller label (`^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$`,
  no `..`). It is metadata only; final artifact IDs and storage keys belong to
  NereidAgent/Edge/Link.
- `correlation` is an optional string map (at most 32 keys, values up to 512
  bytes) echoed in metadata.
- Unknown JSON fields and payloads over 64 KiB fail closed as
  `capture-request-invalid`.

Each successful trigger emits exactly one set of readings and caches the same
readings locally:

| Reading | Type | Content |
| --- | --- | --- |
| `FrameJPEG` | EdgeX Binary (`image/jpeg`) | Raw JPEG bytes; never JSON/base64 in an event field |
| `CaptureMetadataJSON` | String | Bounded JSON metadata (no image bytes) |
| `InferLatencyMs` | Float64 | Capture round-trip latency |

`InferLatencyMs` remains housekeeping. In capture-only mode a non-empty binary
`FrameJPEG` counts as business content for `PublishMode: nonempty`.
`PublishMode: all` emits all readings, `none` suppresses bus emission, and
`PublishReadings` whitelists names; include `FrameJPEG,CaptureMetadataJSON` to
keep both the image and its metadata. `EmitFrame` is an inference-only setting;
capture-only mode always produces `FrameJPEG` subject to publish filtering.

`CaptureMetadataJSON` fields:

```json
{
  "kind": "image",
  "content_type": "image/jpeg",
  "size_bytes": 123456,
  "sha256": "<lowercase hex sha256>",
  "captured_at": "2026-12-27T08:00:00Z",
  "device_id": "capture-job-01",
  "sensor_id": "camera-01",
  "source_kind": "jpeg",
  "source_device": "",
  "artifact_alias": "evidence-01",
  "correlation": {"mission_id": "m-1", "step_id": "s-2"}
}
```

`sensor_id` falls back to `SourceDevice` and then the EdgeX device name.
`source_device` and optional fields are omitted when empty.

## Errors and limits

Capture failures use stable error codes as the prefix of the EdgeX command
error text and as `LastError`:

| Code | Meaning |
| --- | --- |
| `capture-source-unavailable` | HTTP non-200, connection failure, missing source, or closed source |
| `capture-timeout` | Acquisition exceeded `CaptureTimeoutMs` |
| `capture-canceled` | Caller context canceled or job stopped |
| `capture-non-image` | Response was not a valid JPEG image |
| `capture-oversized-frame` | HTTP response or MJPEG part exceeded 32 MiB |
| `capture-invalid-snapshot-envelope` | Malformed EdgeX Snapshot event or no binary reading |
| `capture-request-invalid` | Malformed/unknown trigger JSON, invalid identifiers, alias, resolution syntax, or correlation |
| `capture-format-unsupported` | Requested format other than JPEG |
| `capture-resolution-unsupported` | Requested resolution did not match source-native size |

A successful capture releases its source before returning. HTTP sources use a
single request; streaming sources subscribe, take one frame, and release, so no
long-lived RTSP reader remains after one-shot capture. `Job.Stop` and caller
cancellation cancel acquisition and release resources.

## RTSP clips and video handoff

NereidInference does not record video clips or implement upload/storage. For a
short RTSP clip, an external media producer (camera/NVR, ffmpeg sidecar, or a
robot-side producer) records the clip into a bounded local spool and hands a
manifest to NereidAgent/NereidEdge/NereidLink. Use `duration_s` in `[1,300]`,
`content_type` such as `video/mp4`, `size_bytes`, `sha256`, capture timestamp,
sensor/source identifiers, and the same caller correlation fields. The final
artifact ID/storage key is assigned upstream. Chunked/resumable upload is not
implemented in this repository.

## Cross-repository handoffs

- **NereidAgent**: invoke generic capability `media.capture_still` against the
  `nereid-inference-capture` device/profile or an equivalent `CaptureOnly`
  device. Write `Trigger` with the JSON payload above; treat `FrameJPEG` as the
  binary media and `CaptureMetadataJSON` as its sidecar. Use
  `CaptureTimeoutMs` plus a small transport margin as the command timeout; map
  the stable error codes above to mission failures. Do not expect a model or
  model-ready state.
- **NereidRobot**: robot/ROS-side media producers own camera lifecycle and any
  ROS/robot capture pipeline. If NereidInference owns a camera source, do not
  also open the same camera in the robot producer; hand off stills or clips
  through the generic media/artifact path instead of duplicating ownership.
- **NereidEdge**: forward the raw binary `FrameJPEG` reading as the existing
  Edge media marker (`FrameJPEG` is renamed/consumed by the Edge telemetry
  path). Carry `CaptureMetadataJSON` alongside it so content type, size, hash,
  timestamp, identifiers, alias, and correlation are not lost. Maximum captured
  frame size is 32 MiB; a capture-only event may contain `FrameJPEG`,
  `CaptureMetadataJSON`, and `InferLatencyMs`.
- **NereidLink**: an artifact manifest for a still uses the capture metadata
  fields (`content_type`, `size_bytes`, `sha256`, `captured_at`, identifiers,
  `artifact_alias`, `correlation`) and receives the bytes from the binary
  event/blob path. Link owns artifact IDs, storage keys, signed URLs, and future
  chunked/resumable upload for video/rosbag clips; no upload API is implemented
  here.
- **NereidPilot/Fleet**: capability snapshots should advertise
  `media.capture_still` with the `nereid-inference-capture` profile and
  supported source kinds (`jpeg`, `onvif-snapshot`, `rtsp`, `rtsp-udp`,
  `onvif-camera`, `mpjpeg`), optional `sensor_id`/`resolution`/`format`/
  `artifact_alias`/`correlation` request fields, JPEG-only still output, and the
  timeout range `1..600000` ms (default `10000`). Do not publish patrol-specific
  capability metadata.
