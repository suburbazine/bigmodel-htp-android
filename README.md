# BigModel HTP (Android)

Android foreground service and ONNX Runtime QNN Hexagon HTP v81 inference server for offloading Chestnut-class driving models (`commaai/openpilot_driving_models`) from a Comma Four over USB-C CDC-ECM or 5 GHz Wi-Fi.

## Features

- Native Hugging Face model browser for `commaai/openpilot_driving_models` (Impala v1.1, Impala v1.0, Springbock, Warthog, and auto-discovery of future checkpoints).
- On-device ONNX sanitization (`org.tinygrad:Contiguous` to `Identity` via streaming `mmap`, under 4 MB RAM) and Hexagon HTP v81 FP16 context compilation.
- Zero-copy `QnnHtpShared` ping-pong state buffers (~30–32 ms HTP inference, 20 Hz real-time over USB-C CDC-ECM).
- `RBM1` binary TCP protocol on port `:9090` (`TCP_NODELAY`, `TCP_QUICKACK`, `IPTOS_LOWDELAY`, 8,264-byte wire output slice).
- `specialUse` foreground service (no Android 15/16 6-hour `dataSync` cap) with `PARTIAL_WAKE_LOCK`, `WIFI_MODE_FULL_LOW_LATENCY`, and optional auto-start for Samsung Modes & Routines.

## Requirements

- Android 13–16 device with Qualcomm Snapdragon 8 Elite Gen 5 (`SM8850` / Hexagon HTP v81), such as Galaxy S26 series or OnePlus 15. No root required.
- Pairs with `openpilot/sunnypilot/modeld_v2/remote_bigmodel.py` in `sunnypilot-mici-linux-7.3`.

## Quick Install

Download `BigModelHTP-s26-v1.1.apk` from Releases, install on the phone, pick a model (for example Impala v1.1), tap **Download** to compile on-device (~45 s), and tap **Start Server**.

## Building From Source

Requires Android SDK (API 35, Build Tools 36.0.0, NDK 28), JDK 17, and Python 3.

```powershell
$env:ANDROID_SDK_ROOT = "$env:LOCALAPPDATA\Android\Sdk"
$env:JAVA_HOME = "C:\path\to\jdk-17"
.\build_apk.ps1
```

The build script downloads official Maven artifacts (`onnxruntime-android-qnn` 1.29.0 and `com.qualcomm.qti:qnn-runtime` 2.53.0) into `deps/` on first run.
