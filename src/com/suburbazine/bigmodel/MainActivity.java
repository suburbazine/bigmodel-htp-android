package com.suburbazine.bigmodel;

import android.app.Activity;
import android.app.PictureInPictureParams;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.res.Configuration;
import android.graphics.Color;
import android.graphics.Typeface;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.provider.Settings;
import android.util.Rational;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.widget.AdapterView;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.Spinner;
import android.widget.TextView;
import java.io.File;
import java.net.Inet4Address;
import java.net.InetAddress;
import java.net.NetworkInterface;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

public class MainActivity extends Activity {
    private TextView statusView;
    private TextView ipView;
    private TextView statsView;
    private Spinner modelSpinner;
    private Button refreshBtn;
    private Button downloadBtn;
    private Button deleteBtn;
    private Button toggleBtn;
    private Button stopBtn;
    private Button overlayPermBtn;
    private CheckBox autoStartBox;
    private CheckBox autoPipBox;
    private ScrollView fullView;
    private LinearLayout pipView;
    private TextView pipTitleView;
    private TextView pipStatsView;
    private boolean inPipMode = false;
    private Boolean lastAutoPipEnabled = null;
    private long lastEnvPollMs = 0L;
    private String cachedEndpointText = "";

    private final List<ModelCatalog.Entry> catalog = new ArrayList<>();
    private ArrayAdapter<ModelCatalog.Entry> spinnerAdapter;
    private final Handler handler = new Handler(Looper.getMainLooper());
    private boolean wasDownloading = false;

    private final Runnable pollTask = new Runnable() {
        @Override
        public void run() {
            refreshUi();
            handler.postDelayed(this, inPipMode ? 1000 : 500);
        }
    };

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        ScrollView scroll = new ScrollView(this);
        scroll.setBackgroundColor(Color.parseColor("#111318"));
        fullView = scroll;

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(44, 88, 44, 48);
        scroll.addView(root);

        TextView title = new TextView(this);
        title.setText("BigModel HTP v81");
        title.setTextColor(Color.WHITE);
        title.setTextSize(24);
        title.setTypeface(Typeface.DEFAULT_BOLD);
        root.addView(title);

        TextView sub = new TextView(this);
        sub.setText("commaai/openpilot_driving_models • QNN HTP v81 FP16 • RBM1 :9090");
        sub.setTextColor(Color.parseColor("#8FA0B8"));
        sub.setTextSize(13);
        sub.setPadding(0, 6, 0, 20);
        root.addView(sub);

        ipView = makeCard(root, "#1A1F2A", "#6CE5B1", 14);
        statusView = makeCard(root, "#1A1F2A", "#FFFFFF", 14);

        TextView pickerLbl = new TextView(this);
        pickerLbl.setText("Model Checkpoint (Hugging Face + Local Cache):");
        pickerLbl.setTextColor(Color.parseColor("#94A3B8"));
        pickerLbl.setTextSize(13);
        pickerLbl.setPadding(4, 4, 0, 8);
        root.addView(pickerLbl);

        modelSpinner = new Spinner(this);
        modelSpinner.setBackgroundColor(Color.parseColor("#1E293B"));
        modelSpinner.setPadding(16, 16, 16, 16);
        spinnerAdapter = new ArrayAdapter<ModelCatalog.Entry>(this, android.R.layout.simple_spinner_item, catalog) {
            @Override
            public View getView(int position, View convertView, ViewGroup parent) {
                TextView tv = (TextView) super.getView(position, convertView, parent);
                tv.setTextColor(Color.WHITE);
                tv.setTextSize(14);
                tv.setPadding(12, 16, 12, 16);
                return tv;
            }
            @Override
            public View getDropDownView(int position, View convertView, ViewGroup parent) {
                TextView tv = (TextView) super.getDropDownView(position, convertView, parent);
                tv.setBackgroundColor(Color.parseColor("#1E293B"));
                ModelCatalog.Entry item = getItem(position);
                tv.setTextColor(item != null && item.isCompiled ? Color.parseColor("#6CE5B1") : Color.WHITE);
                tv.setTextSize(14);
                tv.setPadding(24, 24, 24, 24);
                return tv;
            }
        };
        modelSpinner.setAdapter(spinnerAdapter);
        modelSpinner.setOnItemSelectedListener(new AdapterView.OnItemSelectedListener() {
            @Override
            public void onItemSelected(AdapterView<?> p, View v, int pos, long id) {
                if (pos >= 0 && pos < catalog.size()) {
                    getPrefs().edit().putString("selected_ctx", catalog.get(pos).ctxFileName).apply();
                }
                refreshUi();
            }
            @Override public void onNothingSelected(AdapterView<?> p) {}
        });
        root.addView(modelSpinner);

        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        LinearLayout.LayoutParams rlp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        rlp.topMargin = 14;
        rlp.bottomMargin = 14;
        row.setLayoutParams(rlp);

        refreshBtn = makeRowBtn("Refresh", "#334155", 0.9f, 8);
        refreshBtn.setOnClickListener(v -> refreshCatalogFromRepo());
        row.addView(refreshBtn);

        downloadBtn = makeRowBtn("Download", "#2563EB", 1.3f, 8);
        downloadBtn.setOnClickListener(v -> onDownloadClicked());
        row.addView(downloadBtn);

        deleteBtn = makeRowBtn("Delete", "#7F1D1D", 0.8f, 0);
        deleteBtn.setOnClickListener(v -> onDeleteClicked());
        row.addView(deleteBtn);
        root.addView(row);

        statsView = makeCard(root, "#1A1F2A", "#CBD5E1", 13);

        autoStartBox = new CheckBox(this);
        autoStartBox.setText("Auto-start server on launch (for Samsung Routines)");
        autoStartBox.setTextColor(Color.parseColor("#CBD5E1"));
        autoStartBox.setTextSize(13);
        autoStartBox.setChecked(getPrefs().getBoolean("auto_start", false));
        autoStartBox.setOnCheckedChangeListener((b, checked) ->
                getPrefs().edit().putBoolean("auto_start", checked).apply());
        root.addView(autoStartBox);

        autoPipBox = new CheckBox(this);
        autoPipBox.setText("Floating mini PiP badge (optional when 'Appear on top' is granted)");
        autoPipBox.setTextColor(Color.parseColor("#CBD5E1"));
        autoPipBox.setTextSize(13);
        boolean defaultPip = !Settings.canDrawOverlays(this);
        autoPipBox.setChecked(getPrefs().getBoolean("auto_pip", defaultPip));
        autoPipBox.setOnCheckedChangeListener((b, checked) -> {
            getPrefs().edit().putBoolean("auto_pip", checked).apply();
            lastAutoPipEnabled = null;
            updateAutoPipParams();
        });
        root.addView(autoPipBox);

        overlayPermBtn = new Button(this);
        overlayPermBtn.setText("Enable 'Appear on top' (invisible anti-freeze keep-alive)");
        overlayPermBtn.setTextSize(13);
        overlayPermBtn.setAllCaps(false);
        overlayPermBtn.setBackgroundColor(Color.parseColor("#0F766E"));
        overlayPermBtn.setTextColor(Color.WHITE);
        overlayPermBtn.setPadding(20, 20, 20, 20);
        LinearLayout.LayoutParams olp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        olp.topMargin = 10;
        overlayPermBtn.setLayoutParams(olp);
        overlayPermBtn.setOnClickListener(v -> {
            Intent i = new Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                    Uri.parse("package:" + getPackageName()));
            startActivity(i);
        });
        root.addView(overlayPermBtn);

        toggleBtn = new Button(this);
        toggleBtn.setTextSize(16);
        toggleBtn.setAllCaps(false);
        toggleBtn.setPadding(24, 30, 24, 30);
        LinearLayout.LayoutParams tlp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        tlp.topMargin = 12;
        toggleBtn.setLayoutParams(tlp);
        toggleBtn.setOnClickListener(v -> onPrimaryClicked());
        root.addView(toggleBtn);

        stopBtn = new Button(this);
        stopBtn.setText("Stop BigModel Server");
        stopBtn.setTextSize(15);
        stopBtn.setAllCaps(false);
        stopBtn.setBackgroundColor(Color.parseColor("#DC2626"));
        stopBtn.setTextColor(Color.WHITE);
        stopBtn.setPadding(24, 24, 24, 24);
        LinearLayout.LayoutParams slp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        slp.topMargin = 10;
        stopBtn.setLayoutParams(slp);
        stopBtn.setOnClickListener(v -> {
            if (BigModelService.isDownloading) {
                Intent svc = new Intent(this, BigModelService.class);
                svc.setAction(BigModelService.ACTION_CANCEL_INSTALL);
                startService(svc);
            } else {
                stopServer();
            }
        });
        root.addView(stopBtn);

        pipView = new LinearLayout(this);
        pipView.setOrientation(LinearLayout.VERTICAL);
        pipView.setGravity(Gravity.CENTER);
        pipView.setBackgroundColor(Color.parseColor("#111318"));
        pipView.setPadding(16, 12, 16, 12);
        pipView.setVisibility(View.GONE);

        pipTitleView = new TextView(this);
        pipTitleView.setText("BigModel HTP");
        pipTitleView.setTextColor(Color.parseColor("#6CE5B1"));
        pipTitleView.setTextSize(13);
        pipTitleView.setTypeface(Typeface.DEFAULT_BOLD);
        pipTitleView.setGravity(Gravity.CENTER);
        pipView.addView(pipTitleView);

        pipStatsView = new TextView(this);
        pipStatsView.setText("Idle");
        pipStatsView.setTextColor(Color.WHITE);
        pipStatsView.setTextSize(12);
        pipStatsView.setTypeface(Typeface.MONOSPACE);
        pipStatsView.setGravity(Gravity.CENTER);
        pipStatsView.setPadding(0, 4, 0, 0);
        pipView.addView(pipStatsView);

        FrameLayout container = new FrameLayout(this);
        container.setBackgroundColor(Color.parseColor("#111318"));
        container.addView(scroll, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT));
        container.addView(pipView, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT));

        setContentView(container);
        requestPermissions(new String[]{"android.permission.POST_NOTIFICATIONS"}, 1);

        loadLocalCatalog();
        refreshCatalogFromRepo();
        handleAutoStartIntent(getIntent());
        updateAutoPipParams();
    }

    private PictureInPictureParams buildPipParams(boolean autoEnter) {
        PictureInPictureParams.Builder b = new PictureInPictureParams.Builder()
                .setAspectRatio(new Rational(1, 1));
        if (Build.VERSION.SDK_INT >= 31) {
            b.setAutoEnterEnabled(autoEnter);
            b.setSeamlessResizeEnabled(true);
        }
        return b.build();
    }

    private boolean wantAutoPip() {
        boolean defaultPip = !Settings.canDrawOverlays(this);
        return getPrefs().getBoolean("auto_pip", defaultPip)
                && (BigModelService.isRunning || BigModelService.isStarting);
    }

    private void updateAutoPipParams() {
        boolean want = wantAutoPip();
        if (lastAutoPipEnabled != null && lastAutoPipEnabled == want) return;
        lastAutoPipEnabled = want;
        try {
            setPictureInPictureParams(buildPipParams(want));
        } catch (Throwable ignored) {}
    }

    @Override
    protected void onUserLeaveHint() {
        super.onUserLeaveHint();
        if (wantAutoPip() && !isInPictureInPictureMode()) {
            try {
                enterPictureInPictureMode(buildPipParams(true));
            } catch (Throwable ignored) {}
        }
    }

    @Override
    public void onPictureInPictureModeChanged(boolean isInPictureInPictureMode, Configuration newConfig) {
        super.onPictureInPictureModeChanged(isInPictureInPictureMode, newConfig);
        inPipMode = isInPictureInPictureMode;
        if (fullView != null) fullView.setVisibility(inPipMode ? View.GONE : View.VISIBLE);
        if (pipView != null) pipView.setVisibility(inPipMode ? View.VISIBLE : View.GONE);
        refreshUi();
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        handleAutoStartIntent(intent);
    }

    private void handleAutoStartIntent(Intent intent) {
        if (intent != null && intent.hasExtra("auto_pip")) {
            boolean pipPref = intent.getBooleanExtra("auto_pip", true);
            getPrefs().edit().putBoolean("auto_pip", pipPref).apply();
            if (autoPipBox != null) autoPipBox.setChecked(pipPref);
            lastAutoPipEnabled = null;
            updateAutoPipParams();
        }
        String installHf = intent != null ? intent.getStringExtra("install_hf_path") : null;
        if (installHf != null && !installHf.isEmpty() && !BigModelService.isDownloading && !BigModelService.isStarting) {
            String ctxFile = intent.getStringExtra(BigModelService.EXTRA_MODEL);
            String display = intent.getStringExtra(BigModelService.EXTRA_DISPLAY);
            if (ctxFile != null && !ctxFile.isEmpty()) {
                getPrefs().edit().putString("selected_ctx", ctxFile).apply();
                Intent svc = new Intent(this, BigModelService.class);
                svc.setAction(BigModelService.ACTION_INSTALL_MODEL);
                svc.putExtra(BigModelService.EXTRA_HF_PATH, installHf);
                svc.putExtra(BigModelService.EXTRA_MODEL, ctxFile);
                svc.putExtra(BigModelService.EXTRA_DISPLAY, display != null ? display : ctxFile);
                startForegroundService(svc);
                refreshUi();
                return;
            }
        }
        boolean extraStart = intent != null && intent.getBooleanExtra("auto_start", false);
        boolean prefStart = getPrefs().getBoolean("auto_start", false);
        String explicitModel = intent != null ? intent.getStringExtra(BigModelService.EXTRA_MODEL) : null;
        boolean wantHotSwitch = extraStart && explicitModel != null && !explicitModel.equals(BigModelService.activeModelFile);
        if ((extraStart || prefStart) && (!BigModelService.isRunning || wantHotSwitch)
                && !BigModelService.isStarting && !BigModelService.isDownloading) {
            String target = explicitModel != null ? explicitModel
                    : getPrefs().getString("selected_ctx", "impala_v1_1_htp_ctx.onnx");
            if (ModelCatalog.isCompiledOnDisk(getExternalFilesDir(null), target)) {
                getPrefs().edit().putString("selected_ctx", target).apply();
                startServerWithModel(target);
            }
        }
    }

    private Button makeRowBtn(String text, String bgHex, float weight, int rightMargin) {
        Button b = new Button(this);
        b.setText(text);
        b.setAllCaps(false);
        b.setTextSize(13);
        b.setBackgroundColor(Color.parseColor(bgHex));
        b.setTextColor(Color.WHITE);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, weight);
        lp.rightMargin = rightMargin;
        b.setLayoutParams(lp);
        return b;
    }

    private SharedPreferences getPrefs() {
        return getSharedPreferences("bigmodel_prefs", MODE_PRIVATE);
    }

    private ModelCatalog.Entry getSelectedEntry() {
        int pos = modelSpinner.getSelectedItemPosition();
        if (pos >= 0 && pos < catalog.size()) return catalog.get(pos);
        return null;
    }

    private void loadLocalCatalog() {
        List<ModelCatalog.Entry> locals = ModelCatalog.loadLocalOnly(getExternalFilesDir(null));
        updateCatalogList(locals);
    }

    private void refreshCatalogFromRepo() {
        refreshBtn.setEnabled(false);
        refreshBtn.setText("...");
        new Thread(() -> {
            try {
                List<ModelCatalog.Entry> list = ModelCatalog.fetchFromRepo(getExternalFilesDir(null));
                handler.post(() -> {
                    updateCatalogList(list);
                    refreshBtn.setEnabled(true);
                    refreshBtn.setText("Refresh");
                });
            } catch (Exception e) {
                handler.post(() -> {
                    if (!BigModelService.isRunning && !BigModelService.isDownloading) {
                        BigModelService.lastStatus = "Repo offline (local cache): " + e.getMessage();
                    }
                    refreshBtn.setEnabled(true);
                    refreshBtn.setText("Refresh");
                    refreshUi();
                });
            }
        }, "catalog-fetch").start();
    }

    private void updateCatalogList(List<ModelCatalog.Entry> next) {
        String wanted = getPrefs().getString("selected_ctx", "impala_v1_1_htp_ctx.onnx");
        catalog.clear();
        catalog.addAll(next);
        spinnerAdapter.notifyDataSetChanged();
        int sel = 0;
        for (int i = 0; i < catalog.size(); i++) {
            if (catalog.get(i).ctxFileName.equals(wanted)) { sel = i; break; }
        }
        if (!catalog.isEmpty()) modelSpinner.setSelection(sel);
        refreshUi();
    }

    private void onDownloadClicked() {
        ModelCatalog.Entry e = getSelectedEntry();
        if (e == null || e.hfPath == null || BigModelService.isDownloading) return;
        Intent svc = new Intent(this, BigModelService.class);
        svc.setAction(BigModelService.ACTION_INSTALL_MODEL);
        svc.putExtra(BigModelService.EXTRA_HF_PATH, e.hfPath);
        svc.putExtra(BigModelService.EXTRA_MODEL, e.ctxFileName);
        svc.putExtra(BigModelService.EXTRA_DISPLAY, e.displayName);
        startForegroundService(svc);
        refreshUi();
    }

    private void onDeleteClicked() {
        ModelCatalog.Entry e = getSelectedEntry();
        if (e == null || !e.isCompiled || BigModelService.isDownloading) return;
        Intent svc = new Intent(this, BigModelService.class);
        svc.setAction(BigModelService.ACTION_DELETE_MODEL);
        svc.putExtra(BigModelService.EXTRA_MODEL, e.ctxFileName);
        svc.putExtra(BigModelService.EXTRA_DISPLAY, e.displayName);
        startService(svc);
        e.isCompiled = false;
        spinnerAdapter.notifyDataSetChanged();
        refreshUi();
    }

    private void startServerWithModel(String modelFile) {
        Intent svc = new Intent(this, BigModelService.class);
        svc.setAction(BigModelService.ACTION_START);
        svc.putExtra(BigModelService.EXTRA_MODEL, modelFile);
        svc.putExtra(BigModelService.EXTRA_PORT, 9090);
        startForegroundService(svc);
        refreshUi();
    }

    private void stopServer() {
        Intent svc = new Intent(this, BigModelService.class);
        svc.setAction(BigModelService.ACTION_STOP);
        startService(svc);
        refreshUi();
    }

    private void onPrimaryClicked() {
        if (BigModelService.isDownloading || BigModelService.isStarting) return;
        ModelCatalog.Entry e = getSelectedEntry();
        if (e == null || !e.isCompiled) return;
        if (BigModelService.isRunning && e.ctxFileName.equals(BigModelService.activeModelFile)) {
            stopServer();
        } else {
            startServerWithModel(e.ctxFileName);
        }
    }

    private TextView makeCard(LinearLayout parent, String bgHex, String fgHex, int sp) {
        TextView tv = new TextView(this);
        tv.setBackgroundColor(Color.parseColor(bgHex));
        tv.setTextColor(Color.parseColor(fgHex));
        tv.setTextSize(sp);
        tv.setTypeface(Typeface.MONOSPACE);
        tv.setPadding(24, 18, 24, 18);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        lp.bottomMargin = 12;
        tv.setLayoutParams(lp);
        parent.addView(tv);
        return tv;
    }

    @Override
    protected void onStart() {
        super.onStart();
        if (BigModelService.isRunning && !BigModelService.overlayActive && Settings.canDrawOverlays(this)
                && !BigModelService.activeModelFile.isEmpty()) {
            startServerWithModel(BigModelService.activeModelFile);
        }
        inPipMode = isInPictureInPictureMode();
        if (fullView != null) fullView.setVisibility(inPipMode ? View.GONE : View.VISIBLE);
        if (pipView != null) pipView.setVisibility(inPipMode ? View.VISIBLE : View.GONE);
        handler.removeCallbacks(pollTask);
        handler.post(pollTask);
    }

    @Override
    protected void onStop() {
        super.onStop();
        handler.removeCallbacks(pollTask);
    }

    private void rescanLocalCompiled() {
        File dir = getExternalFilesDir(null);
        boolean changed = false;
        for (ModelCatalog.Entry e : catalog) {
            boolean now = ModelCatalog.isCompiledOnDisk(dir, e.ctxFileName);
            if (now != e.isCompiled) { e.isCompiled = now; changed = true; }
        }
        if (changed) spinnerAdapter.notifyDataSetChanged();
    }

    private void refreshUi() {
        updateAutoPipParams();

        String raw = "";
        try { raw = BigModelService.nativeGetStats(); } catch (Throwable ignored) {}

        if (inPipMode) {
            if (pipTitleView != null && pipStatsView != null) {
                boolean connected = raw.contains("connected=1");
                pipTitleView.setText(connected ? "HTP LIVE" : (BigModelService.isRunning ? "HTP READY" : "HTP IDLE"));
                pipTitleView.setTextColor(Color.parseColor(connected ? "#6CE5B1" : "#FBBF24"));
                String frames = extractStat(raw, "frames");
                String avg = extractStat(raw, "avg");
                String rx = extractStat(raw, "rx");
                pipStatsView.setText(avg + "ms\nrx " + rx + "ms\n#" + frames);
            }
            return;
        }

        if (wasDownloading && !BigModelService.isDownloading) {
            rescanLocalCompiled();
        }
        wasDownloading = BigModelService.isDownloading;

        long nowMs = System.currentTimeMillis();
        if (cachedEndpointText.isEmpty() || (nowMs - lastEnvPollMs) >= 5000L) {
            lastEnvPollMs = nowMs;
            File dir = getExternalFilesDir(null);
            String freeGb = dir != null ? String.format("  (%.1f GB free)", dir.getUsableSpace() / 1e9) : "";
            cachedEndpointText = "Local Endpoints (:9090)" + freeGb + "\n" + getLocalIps();
        }
        ipView.setText(cachedEndpointText);
        String keepAliveMode = BigModelService.overlayActive ? " [overlay keep-alive]" : "";
        statusView.setText("Status: " + BigModelService.lastStatus + keepAliveMode);
        if (overlayPermBtn != null) {
            overlayPermBtn.setVisibility(Settings.canDrawOverlays(this) ? View.GONE : View.VISIBLE);
        }

        String activeLine = BigModelService.activeModelFile.isEmpty() ? "" : ("active=" + BigModelService.activeModelFile + "\n");
        statsView.setText("Telemetry\n" + activeLine + raw.replace("|", "\n"));

        ModelCatalog.Entry sel = getSelectedEntry();
        boolean busy = BigModelService.isDownloading || BigModelService.isStarting;
        downloadBtn.setEnabled(!busy && sel != null && sel.hfPath != null);
        downloadBtn.setText(sel != null && sel.isCompiled ? "Recompile" : "Download");
        deleteBtn.setEnabled(!busy && sel != null && sel.isCompiled);

        boolean sameActive = BigModelService.isRunning && sel != null && sel.ctxFileName.equals(BigModelService.activeModelFile);
        if (sameActive) {
            toggleBtn.setEnabled(!busy);
            toggleBtn.setText("Running: " + sel.displayName + " (Tap to Stop)");
            toggleBtn.setBackgroundColor(Color.parseColor("#DC2626"));
            toggleBtn.setTextColor(Color.WHITE);
            stopBtn.setVisibility(View.GONE);
        } else if (BigModelService.isRunning && sel != null && sel.isCompiled) {
            toggleBtn.setEnabled(!busy);
            toggleBtn.setText("Switch to " + sel.displayName);
            toggleBtn.setBackgroundColor(Color.parseColor("#D97706"));
            toggleBtn.setTextColor(Color.WHITE);
            stopBtn.setVisibility(View.VISIBLE);
        } else {
            toggleBtn.setEnabled(!busy && sel != null && sel.isCompiled);
            toggleBtn.setText(sel != null && sel.isCompiled
                    ? "Start Server (" + sel.displayName + ")"
                    : "Download & Compile Selected Model First");
            toggleBtn.setBackgroundColor(sel != null && sel.isCompiled
                    ? Color.parseColor("#16A34A") : Color.parseColor("#475569"));
            toggleBtn.setTextColor(Color.WHITE);
            if (BigModelService.isDownloading) {
                stopBtn.setText("Cancel Download");
                stopBtn.setVisibility(View.VISIBLE);
            } else {
                stopBtn.setText("Stop BigModel Server");
                stopBtn.setVisibility(BigModelService.isRunning || BigModelService.isStarting ? View.VISIBLE : View.GONE);
            }
        }
    }

    private String getLocalIps() {
        StringBuilder sb = new StringBuilder();
        boolean hasLan = false;
        boolean hasVpn = false;
        try {
            for (NetworkInterface nif : Collections.list(NetworkInterface.getNetworkInterfaces())) {
                if (!nif.isUp() || nif.isLoopback()) continue;
                String n = nif.getName();
                for (InetAddress addr : Collections.list(nif.getInetAddresses())) {
                    if (addr instanceof Inet4Address) {
                        String ip = addr.getHostAddress();
                        if (n.startsWith("tun") || n.startsWith("wg")) hasVpn = true;
                        if (n.startsWith("wlan") || n.startsWith("swlan") || n.startsWith("ap") || n.startsWith("rndis")) hasLan = true;
                        sb.append("  ").append(n).append(": ").append(ip).append(":9090\n");
                    }
                }
            }
            if (hasLan && hasVpn) {
                sb.append("  [!] VPN active (tun0) may block direct LAN.\n")
                  .append("      Pause VPN or exclude BigModel HTP for 192.168.1.x.");
            }
        } catch (Exception e) {
            sb.append("  (ip lookup error)");
        }
        return sb.length() > 0 ? sb.toString().trim() : "  (no active IPv4 interface)";
    }

    private static String extractStat(String raw, String key) {
        String prefix = key + "=";
        int idx = raw.indexOf(prefix);
        if (idx < 0) return "-";
        int start = idx + prefix.length();
        int end = raw.indexOf('|', start);
        return end < 0 ? raw.substring(start) : raw.substring(start, end);
    }
}
