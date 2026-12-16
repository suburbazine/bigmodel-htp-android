package com.suburbazine.bigmodel;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.graphics.Color;
import android.graphics.PixelFormat;
import android.net.wifi.WifiManager;
import android.os.Build;
import android.os.Handler;
import android.os.IBinder;
import android.os.Looper;
import android.os.PowerManager;
import android.provider.Settings;
import android.util.Log;
import android.view.Gravity;
import android.view.View;
import android.view.WindowManager;
import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.net.HttpURLConnection;

public class BigModelService extends Service {
    public static final String ACTION_START = "com.suburbazine.bigmodel.START";
    public static final String ACTION_STOP = "com.suburbazine.bigmodel.STOP";
    public static final String ACTION_INSTALL_MODEL = "com.suburbazine.bigmodel.INSTALL_MODEL";
    public static final String ACTION_CANCEL_INSTALL = "com.suburbazine.bigmodel.CANCEL_INSTALL";
    public static final String ACTION_DELETE_MODEL = "com.suburbazine.bigmodel.DELETE_MODEL";
    public static final String EXTRA_MODEL = "model_file";
    public static final String EXTRA_HF_PATH = "hf_path";
    public static final String EXTRA_DISPLAY = "display_name";
    public static final String EXTRA_PORT = "port";

    private static final String CHANNEL_ID = "bigmodel_htp_live";
    private static final int NOTIF_ID = 9090;

    public static volatile String lastStatus = "Stopped";
    public static volatile boolean isStarting = false;
    public static volatile boolean isRunning = false;
    public static volatile boolean isDownloading = false;
    public static volatile boolean cancelDownload = false;
    public static volatile boolean overlayActive = false;
    public static volatile String activeModelFile = "";

    private PowerManager.WakeLock wakeLock;
    private WifiManager.WifiLock wifiLock;
    private final Handler mainHandler = new Handler(Looper.getMainLooper());
    private View overlayView;

    static {
        System.loadLibrary("onnxruntime");
        System.loadLibrary("bigmodel_jni");
    }

    private native String nativeStart(String modelPath, String nativeLibDir, int port);
    private native void nativeStop();
    public static native String nativeGetStats();
    public static native String nativeCleanOnnx(String rawPath, String cleanPath);
    public static native String nativeCompileHtp(String cleanPath, String nativeLibDir, String ctxOutPath);

    @Override
    public void onCreate() {
        super.onCreate();
        createNotificationChannel();
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        String action = intent != null ? intent.getAction() : ACTION_START;
        if (ACTION_STOP.equals(action)) {
            stopServerAndSelf();
            return START_NOT_STICKY;
        }

        if (ACTION_CANCEL_INSTALL.equals(action)) {
            cancelDownload = true;
            lastStatus = "Cancelling download...";
            return START_NOT_STICKY;
        }

        if (ACTION_DELETE_MODEL.equals(action)) {
            final String ctxFile = intent.getStringExtra(EXTRA_MODEL);
            final String display = intent.getStringExtra(EXTRA_DISPLAY);
            if (!isDownloading && !isStarting && ctxFile != null) {
                new Thread(() -> {
                    boolean wasActive = isRunning && ctxFile.equals(activeModelFile);
                    if (wasActive) {
                        nativeStop();
                        isRunning = false;
                        activeModelFile = "";
                    }
                    File dir = getExternalFilesDir(null);
                    File cf = new File(dir, ctxFile);
                    File bf = new File(dir, ctxFile.replace(".onnx", "_qnn.bin"));
                    cf.delete();
                    bf.delete();
                    lastStatus = "Deleted cached model: " + (display != null ? display : ctxFile);
                    Log.i("BigModelHTP", lastStatus);
                    if (!isRunning) {
                        releaseLocks();
                        stopForeground(STOP_FOREGROUND_REMOVE);
                        stopSelf();
                    }
                }, "bigmodel-del").start();
            }
            return START_NOT_STICKY;
        }

        if (ACTION_INSTALL_MODEL.equals(action)) {
            final String hfPath = intent.getStringExtra(EXTRA_HF_PATH);
            final String ctxFile = intent.getStringExtra(EXTRA_MODEL);
            final String display = intent.getStringExtra(EXTRA_DISPLAY);
            ensureForeground("Downloading " + display + "...");
            acquireLocks();
            if (!isDownloading && !isStarting) {
                startDownloadAndCompile(hfPath, ctxFile, display);
            }
            return START_STICKY;
        }

        final String modelFile = (intent != null && intent.getStringExtra(EXTRA_MODEL) != null)
                ? intent.getStringExtra(EXTRA_MODEL) : "impala_v1_1_htp_ctx.onnx";
        final int port = (intent != null) ? intent.getIntExtra(EXTRA_PORT, 9090) : 9090;

        ensureForeground("Loading " + modelFile + " on Hexagon HTP...");
        acquireLocks();

        // Allow hot-switching when already running on a different model!
        if (!isStarting && !isDownloading && (!isRunning || !modelFile.equals(activeModelFile))) {
            isStarting = true;
            lastStatus = "Loading " + modelFile + "...";
            new Thread(() -> {
                if (isRunning) {
                    nativeStop();
                    isRunning = false;
                    activeModelFile = "";
                }
                File dir = getExternalFilesDir(null);
                File f = new File(dir, modelFile);
                if (!ModelCatalog.isCompiledOnDisk(dir, modelFile)) {
                    isStarting = false;
                    lastStatus = "Model missing or incomplete: " + modelFile;
                    updateNotification(lastStatus);
                    releaseLocks();
                    stopForeground(STOP_FOREGROUND_REMOVE);
                    stopSelf();
                    return;
                }
                String libDir = getApplicationInfo().nativeLibraryDir;
                String res = nativeStart(f.getAbsolutePath(), libDir, port);
                isStarting = false;
                if (res != null && res.startsWith("OK")) {
                    isRunning = true;
                    activeModelFile = modelFile;
                    lastStatus = "Listening :" + port + " (" + modelFile + ")";
                } else {
                    isRunning = false;
                    activeModelFile = "";
                    lastStatus = "Failed: " + res;
                    releaseLocks();
                    stopForeground(STOP_FOREGROUND_REMOVE);
                    stopSelf();
                }
                Log.i("BigModelHTP", lastStatus);
                updateNotification(lastStatus);
            }, "bigmodel-init").start();
        }
        return START_STICKY;
    }

    private void startDownloadAndCompile(String hfPath, String ctxFileName, String display) {
        isDownloading = true;
        cancelDownload = false;
        new Thread(() -> {
            File dir = getExternalFilesDir(null);
            if (dir != null && !dir.exists()) dir.mkdirs();
            // Stage temp raw/clean ONNX on native F2FS cacheDir (instant mmap, zero FUSE overhead)
            File tmpDir = getCacheDir();
            if (tmpDir == null || !tmpDir.exists()) tmpDir = dir;
            File rawFile = new File(tmpDir, "tmp_raw.onnx");
            File cleanFile = new File(tmpDir, "tmp_clean.onnx");
            File ctxFile = new File(dir, ctxFileName);
            File binFile = new File(dir, ctxFileName.replace(".onnx", "_qnn.bin"));
            try {
                if (isRunning) {
                    nativeStop();
                    isRunning = false;
                    activeModelFile = "";
                }
                String urlStr = ModelCatalog.HF_RESOLVE_BASE + hfPath;
                lastStatus = "Connecting to Hugging Face (" + display + ")...";
                updateNotification(lastStatus);
                HttpURLConnection conn = ModelCatalog.openWithRedirects(urlStr, 15_000, 30_000);
                long total = conn.getContentLengthLong();
                long got = 0;
                long tStart = System.currentTimeMillis();
                long lastUi = 0;
                byte[] buf = new byte[256 * 1024];
                try (InputStream is = conn.getInputStream(); FileOutputStream fos = new FileOutputStream(rawFile)) {
                    int r;
                    while ((r = is.read(buf)) != -1) {
                        if (cancelDownload) throw new RuntimeException("Cancelled by user");
                        fos.write(buf, 0, r);
                        got += r;
                        long now = System.currentTimeMillis();
                        if (now - lastUi >= 400) {
                            lastUi = now;
                            double sec = Math.max(0.1, (now - tStart) / 1000.0);
                            double mbps = (got / 1e6) / sec;
                            int pct = total > 0 ? (int) (100L * got / total) : 0;
                            lastStatus = String.format("Downloading %s: %d%% (%.0f/%.0f MB, %.1f MB/s)",
                                    display, pct, got / 1e6, total / 1e6, mbps);
                            updateNotification(lastStatus);
                        }
                    }
                } finally {
                    conn.disconnect();
                }

                lastStatus = "Sanitizing ONNX (stripping org.tinygrad:Contiguous)...";
                updateNotification(lastStatus);
                String cleanRes = nativeCleanOnnx(rawFile.getAbsolutePath(), cleanFile.getAbsolutePath());
                rawFile.delete();
                if (cleanRes == null || !cleanRes.startsWith("OK")) {
                    throw new RuntimeException("Clean failed: " + cleanRes);
                }

                // ORT QNN EP refuses to overwrite an existing ep.context_file_path; remove old files now.
                if (ctxFile.exists()) ctxFile.delete();
                if (binFile.exists()) binFile.delete();

                lastStatus = "Compiling " + display + " for Hexagon HTP v81 (~30-45s)...";
                updateNotification(lastStatus);
                String libDir = getApplicationInfo().nativeLibraryDir;
                String compRes = nativeCompileHtp(cleanFile.getAbsolutePath(), libDir, ctxFile.getAbsolutePath());
                cleanFile.delete();
                if (compRes == null || !compRes.startsWith("OK")) {
                    ctxFile.delete();
                    binFile.delete();
                    throw new RuntimeException("Compile failed: " + compRes);
                }
                lastStatus = "Ready: " + display + " (" + compRes + ")";
                Log.i("BigModelHTP", lastStatus);
                updateNotification(lastStatus);
            } catch (Exception e) {
                rawFile.delete();
                cleanFile.delete();
                lastStatus = "Install failed: " + e.getMessage();
                Log.e("BigModelHTP", lastStatus, e);
                updateNotification(lastStatus);
            } finally {
                isDownloading = false;
                if (!isRunning) {
                    releaseLocks();
                    stopForeground(STOP_FOREGROUND_REMOVE);
                    stopSelf();
                }
            }
        }, "bigmodel-install").start();
    }

    private void ensureForeground(String text) {
        Notification notif = buildNotification(text);
        if (Build.VERSION.SDK_INT >= 34) {
            startForeground(NOTIF_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE);
        } else {
            startForeground(NOTIF_ID, notif);
        }
    }

    private void acquireLocks() {
        if (wakeLock == null) {
            PowerManager pm = (PowerManager) getSystemService(Context.POWER_SERVICE);
            wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "BigModelHTP::InferenceWakeLock");
            wakeLock.setReferenceCounted(false);
            wakeLock.acquire();
        }
        if (wifiLock == null) {
            WifiManager wm = (WifiManager) getApplicationContext().getSystemService(Context.WIFI_SERVICE);
            wifiLock = wm.createWifiLock(WifiManager.WIFI_MODE_FULL_LOW_LATENCY, "BigModelHTP::LowLatencyWifi");
            wifiLock.setReferenceCounted(false);
            wifiLock.acquire();
        }
        attachOverlayKeepAlive();
    }

    private void releaseLocks() {
        detachOverlayKeepAlive();
        if (wifiLock != null && wifiLock.isHeld()) wifiLock.release();
        if (wakeLock != null && wakeLock.isHeld()) wakeLock.release();
        wifiLock = null;
        wakeLock = null;
    }

    private void attachOverlayKeepAlive() {
        mainHandler.post(() -> {
            if (overlayView != null) return;
            if (!Settings.canDrawOverlays(this)) {
                overlayActive = false;
                return;
            }
            try {
                WindowManager wm = (WindowManager) getSystemService(Context.WINDOW_SERVICE);
                if (wm == null) return;
                View v = new View(this);
                v.setBackgroundColor(Color.TRANSPARENT);
                WindowManager.LayoutParams lp = new WindowManager.LayoutParams(
                        1, 1,
                        WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
                        WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE
                                | WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE
                                | WindowManager.LayoutParams.FLAG_NOT_TOUCH_MODAL
                                | WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
                        PixelFormat.TRANSLUCENT);
                lp.gravity = Gravity.TOP | Gravity.START;
                lp.x = 0;
                lp.y = 0;
                wm.addView(v, lp);
                overlayView = v;
                overlayActive = true;
                Log.i("BigModelHTP", "Attached 1x1 transparent overlay keep-alive");
            } catch (Throwable t) {
                overlayActive = false;
                Log.w("BigModelHTP", "Overlay keep-alive unavailable: " + t.getMessage());
            }
        });
    }

    private void detachOverlayKeepAlive() {
        mainHandler.post(() -> {
            if (overlayView != null) {
                try {
                    WindowManager wm = (WindowManager) getSystemService(Context.WINDOW_SERVICE);
                    if (wm != null) wm.removeViewImmediate(overlayView);
                } catch (Throwable ignored) {}
                overlayView = null;
            }
            overlayActive = false;
        });
    }

    private void stopServerAndSelf() {
        new Thread(() -> {
            nativeStop();
            isRunning = false;
            isStarting = false;
            activeModelFile = "";
            lastStatus = "Stopped";
            releaseLocks();
            stopForeground(STOP_FOREGROUND_REMOVE);
            stopSelf();
        }, "bigmodel-stop").start();
    }

    @Override
    public void onDestroy() {
        nativeStop();
        isRunning = false;
        isStarting = false;
        activeModelFile = "";
        releaseLocks();
        super.onDestroy();
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }

    private void createNotificationChannel() {
        NotificationManager nm = getSystemService(NotificationManager.class);
        if (nm == null) return;
        nm.deleteNotificationChannel("bigmodel_htp_channel");
        NotificationChannel ch = new NotificationChannel(
                CHANNEL_ID, "BigModel HTP Server", NotificationManager.IMPORTANCE_DEFAULT);
        ch.setSound(null, null);
        ch.enableVibration(false);
        ch.setShowBadge(false);
        nm.createNotificationChannel(ch);
    }

    private Notification buildNotification(String text) {
        Intent openIntent = new Intent(this, MainActivity.class);
        openIntent.addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP | Intent.FLAG_ACTIVITY_CLEAR_TOP);
        PendingIntent pi = PendingIntent.getActivity(this, 0, openIntent, PendingIntent.FLAG_IMMUTABLE);
        return new Notification.Builder(this, CHANNEL_ID)
                .setContentTitle("BigModel HTP v81")
                .setContentText(text)
                .setSmallIcon(android.R.drawable.ic_menu_compass)
                .setContentIntent(pi)
                .setOngoing(true)
                .setOnlyAlertOnce(true)
                .build();
    }

    private void updateNotification(String text) {
        NotificationManager nm = getSystemService(NotificationManager.class);
        if (nm != null) nm.notify(NOTIF_ID, buildNotification(text));
    }
}
