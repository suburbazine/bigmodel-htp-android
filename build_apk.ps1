param(
  [string]$SdkRoot = $env:ANDROID_SDK_ROOT,
  [string]$JavaHome = $env:JAVA_HOME,
  [string]$BuildToolsVer = "36.0.0",
  [string]$NdkVer = "28.2.13676358",
  [string]$OutApk = "BigModelHTP-s26-v1.2.apk"
)

if (-not $SdkRoot) { $SdkRoot = Join-Path $env:LOCALAPPDATA "Android\Sdk" }
if (-not (Test-Path $SdkRoot)) { throw "Android SDK not found at $SdkRoot; pass -SdkRoot or set ANDROID_SDK_ROOT" }
$javac = if ($JavaHome) { Join-Path $JavaHome "bin\javac.exe" } else { (Get-Command javac -ErrorAction Stop).Source }
$keytool = if ($JavaHome) { Join-Path $JavaHome "bin\keytool.exe" } else { (Get-Command keytool -ErrorAction Stop).Source }

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$deps = Join-Path $root "deps"
$build = Join-Path $root "build"
$bt = Join-Path $SdkRoot "build-tools\$BuildToolsVer"
$androidJar = Join-Path $SdkRoot "platforms\android-35\android.jar"
$clang = Join-Path $SdkRoot "ndk\$NdkVer\toolchains\llvm\prebuilt\windows-x86_64\bin\aarch64-linux-android33-clang++.cmd"

New-Item -ItemType Directory -Force "$deps", "$build\classes", "$build\dex", "$build\lib\arm64-v8a" | Out-Null

# Download ONNX Runtime QNN & Qualcomm QNN runtime AARs from Maven Central if missing
if (-not (Test-Path "$deps\ort\jni\arm64-v8a\libonnxruntime.so")) {
  Write-Host "Fetching onnxruntime-android-qnn 1.29.0..."
  curl.exe -fsSL -o "$deps\ort.aar" "https://repo1.maven.org/maven2/com/microsoft/onnxruntime/onnxruntime-android-qnn/1.29.0/onnxruntime-android-qnn-1.29.0.aar"
  if ($LASTEXITCODE -ne 0) { throw "Failed to download onnxruntime-android-qnn" }
  python -c "import zipfile; zipfile.ZipFile(r'$deps\ort.aar').extractall(r'$deps\ort')"
}
if (-not (Test-Path "$deps\qnn\jni\arm64-v8a\libQnnHtpV81Skel.so")) {
  Write-Host "Fetching com.qualcomm.qti:qnn-runtime 2.53.0..."
  curl.exe -fsSL -o "$deps\qnn.aar" "https://repo1.maven.org/maven2/com/qualcomm/qti/qnn-runtime/2.53.0/qnn-runtime-2.53.0.aar"
  if ($LASTEXITCODE -ne 0) { throw "Failed to download qnn-runtime" }
  python -c "import zipfile; zipfile.ZipFile(r'$deps\qnn.aar').extractall(r'$deps\qnn')"
}

Remove-Item -Recurse -Force "$build\classes\*", "$build\dex\*" -ErrorAction SilentlyContinue

Write-Host "1. Compiling libbigmodel_jni.so..."
& $clang -O3 -std=c++17 -shared -fPIC `
  "-I$deps\ort\headers" `
  "-I$root\native" `
  "$root\jni\bigmodel_jni.cc" `
  "-L$deps\ort\jni\arm64-v8a" `
  -lonnxruntime -llog -static-libstdc++ `
  '-Wl,-z,max-page-size=16384' `
  -o "$build\lib\arm64-v8a\libbigmodel_jni.so"
if ($LASTEXITCODE -ne 0) { throw "JNI compile failed" }

Write-Host "2. Compiling Java -> DEX..."
& $javac -encoding UTF-8 -source 11 -target 11 -cp $androidJar -d "$build\classes" `
  "$root\src\com\suburbazine\bigmodel\ModelCatalog.java" `
  "$root\src\com\suburbazine\bigmodel\BigModelService.java" `
  "$root\src\com\suburbazine\bigmodel\MainActivity.java"
if ($LASTEXITCODE -ne 0) { throw "javac failed" }

$classFiles = Get-ChildItem -Recurse "$build\classes" -Filter *.class | ForEach-Object { $_.FullName }
& "$bt\d8.bat" --min-api 33 --lib $androidJar --output "$build\dex" @classFiles
if ($LASTEXITCODE -ne 0) { throw "d8 failed" }

Write-Host "3. Linking AndroidManifest.xml..."
& "$bt\aapt2.exe" link -o "$build\base.apk" -I $androidJar --manifest "$root\AndroidManifest.xml" --min-sdk-version 33 --target-sdk-version 35
if ($LASTEXITCODE -ne 0) { throw "aapt2 link failed" }

Write-Host "4. Assembling APK..."
$pyPack = @"
import zipfile, os, glob
root = r"$root"
build = r"$build"
deps = r"$deps"
so_files = [
    os.path.join(build, "lib", "arm64-v8a", "libbigmodel_jni.so"),
    os.path.join(deps, "ort", "jni", "arm64-v8a", "libonnxruntime.so"),
    os.path.join(deps, "qnn", "jni", "arm64-v8a", "libQnnHtp.so"),
    os.path.join(deps, "qnn", "jni", "arm64-v8a", "libQnnHtpPrepare.so"),
    os.path.join(deps, "qnn", "jni", "arm64-v8a", "libQnnHtpV81Stub.so"),
    os.path.join(deps, "qnn", "jni", "arm64-v8a", "libQnnHtpV81Skel.so"),
    os.path.join(deps, "qnn", "jni", "arm64-v8a", "libQnnSystem.so"),
]
with zipfile.ZipFile(os.path.join(build, "base.apk"), "r") as zin, zipfile.ZipFile(os.path.join(build, "unaligned.apk"), "w") as zout:
    for item in zin.infolist():
        zout.writestr(item, zin.read(item.filename))
    for dex in glob.glob(os.path.join(build, "dex", "*.dex")):
        zout.write(dex, os.path.basename(dex), compress_type=zipfile.ZIP_DEFLATED)
    for so in so_files:
        assert os.path.exists(so), f"Missing {so}"
        zout.write(so, "lib/arm64-v8a/" + os.path.basename(so), compress_type=zipfile.ZIP_DEFLATED)
"@
$pyPack | python -
if ($LASTEXITCODE -ne 0) { throw "APK assembly failed" }

& "$bt\zipalign.exe" -f 4 "$build\unaligned.apk" "$build\aligned.apk"
if ($LASTEXITCODE -ne 0) { throw "zipalign failed" }

$ks = "$build\debug.keystore"
if (-not (Test-Path $ks)) {
  & $keytool -genkeypair -v -keystore $ks -storepass android -alias bigmodel -keypass android -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=BigModelHTP,O=Local,C=US"
  if ($LASTEXITCODE -ne 0) { throw "keytool failed" }
}

$finalApk = Join-Path $root $OutApk
& "$bt\apksigner.bat" sign --ks $ks --ks-pass pass:android --key-pass pass:android --out $finalApk "$build\aligned.apk"
if ($LASTEXITCODE -ne 0) { throw "apksigner failed" }

Write-Host ("Built signed APK: {0} ({1:N2} MB)" -f $finalApk, ((Get-Item $finalApk).Length / 1MB))
