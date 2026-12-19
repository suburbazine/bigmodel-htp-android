package com.suburbazine.bigmodel;

import org.json.JSONArray;
import org.json.JSONObject;
import java.io.BufferedReader;
import java.io.File;
import java.io.InputStreamReader;
import java.net.HttpURLConnection;
import java.net.URL;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

public class ModelCatalog {
    public static final String HF_TREE_URL =
            "https://huggingface.co/api/models/commaai/openpilot_driving_models/tree/main?recursive=true";
    public static final String HF_RESOLVE_BASE =
            "https://huggingface.co/commaai/openpilot_driving_models/resolve/main/";

    public static class Entry {
        public final String id;          // short checkpoint prefix or local stem
        public final String displayName;
        public final String hfPath;      // null if local-only
        public final String ctxFileName; // <slug>_htp_ctx.onnx
        public final long sizeBytes;
        public boolean isCompiled;

        public Entry(String id, String displayName, String hfPath, String ctxFileName, long sizeBytes, boolean isCompiled) {
            this.id = id;
            this.displayName = displayName;
            this.hfPath = hfPath;
            this.ctxFileName = ctxFileName;
            this.sizeBytes = sizeBytes;
            this.isCompiled = isCompiled;
        }

        @Override
        public String toString() {
            String tag = isCompiled ? "[READY]" : "[CLOUD]";
            String mb = sizeBytes > 0 ? String.format(" (%.0f MB)", sizeBytes / 1e6) : "";
            return tag + " " + displayName + mb;
        }
    }

    // Verified against commaai/openpilot commits & sunnypilot Chestnut manifest (newest first).
    private static final Map<String, String[]> KNOWN = new LinkedHashMap<>();
    static {
        // prefix -> { displayName, ctxFileName }
        KNOWN.put("7b28765f", new String[]{"Impala v1.2b (7b28765f)", "model_7b28765f_htp_ctx.onnx"});
        KNOWN.put("0468a55e", new String[]{"Impala v1.2 (0468a55e)", "model_0468a55e_htp_ctx.onnx"});
        KNOWN.put("3b61cf0d", new String[]{"Impala v1.1 (3b61cf0d)", "impala_v1_1_htp_ctx.onnx"});
        KNOWN.put("c5a2b4de", new String[]{"Impala v1.0 (c5a2b4de)", "impala_v1_0_htp_ctx.onnx"});
        KNOWN.put("96459b27", new String[]{"Springbock (96459b27)", "springbock_htp_ctx.onnx"});
        KNOWN.put("f835f455", new String[]{"Warthog (f835f455)", "warthog_htp_ctx.onnx"});
        KNOWN.put("2830994e", new String[]{"Behavior Cond. (2830994e)", "behavior_cond_htp_ctx.onnx"});
        KNOWN.put("3f1a78e6", new String[]{"Fairy Tale v1.1 (3f1a78e6)", "fairy_tale_v1_1_htp_ctx.onnx"});
        KNOWN.put("e0623b24", new String[]{"Fairy Tale v1.0 (e0623b24)", "fairy_tale_v1_0_htp_ctx.onnx"});
        KNOWN.put("ea2f516f", new String[]{"Light Speed 2 (ea2f516f)", "light_speed_2_htp_ctx.onnx"});
        KNOWN.put("f22b8b34", new String[]{"Light Speed (f22b8b34)", "light_speed_htp_ctx.onnx"});
        KNOWN.put("8d736683", new String[]{"Mountain Dew v3 (8d736683)", "mountain_dew_v3_htp_ctx.onnx"});
        KNOWN.put("870a4823", new String[]{"Mountain Dew (870a4823)", "mountain_dew_htp_ctx.onnx"});
    }

    public static HttpURLConnection openWithRedirects(String urlStr, int connectMs, int readMs) throws Exception {
        String cur = urlStr;
        for (int hops = 0; hops < 8; hops++) {
            HttpURLConnection conn = (HttpURLConnection) new URL(cur).openConnection();
            conn.setInstanceFollowRedirects(false);
            conn.setConnectTimeout(connectMs);
            conn.setReadTimeout(readMs);
            conn.setRequestProperty("User-Agent", "BigModelHTP/1.1");
            int code = conn.getResponseCode();
            if (code == 301 || code == 302 || code == 303 || code == 307 || code == 308) {
                String loc = conn.getHeaderField("Location");
                conn.disconnect();
                if (loc == null || loc.isEmpty()) {
                    throw new RuntimeException("Redirect " + code + " without Location");
                }
                cur = new URL(new URL(cur), loc).toString();
                continue;
            }
            if (code != 200) {
                conn.disconnect();
                throw new RuntimeException("HTTP " + code);
            }
            return conn;
        }
        throw new RuntimeException("Too many redirects");
    }

    public static boolean isCompiledOnDisk(File dir, String ctxFileName) {
        if (dir == null || ctxFileName == null) return false;
        File cf = new File(dir, ctxFileName);
        File bf = new File(dir, ctxFileName.replace(".onnx", "_qnn.bin"));
        return cf.exists() && cf.length() > 100 && bf.exists() && bf.length() > 100_000_000L;
    }

    public static List<Entry> loadLocalOnly(File dir) {
        List<Entry> out = new ArrayList<>();
        if (dir == null || !dir.exists()) return out;
        File[] files = dir.listFiles();
        if (files == null) return out;
        for (File f : files) {
            String name = f.getName();
            if (name.endsWith("_htp_ctx.onnx") && isCompiledOnDisk(dir, name)) {
                File bin = new File(dir, name.replace(".onnx", "_qnn.bin"));
                String label = name.replace("_htp_ctx.onnx", "");
                for (String[] info : KNOWN.values()) {
                    if (info[1].equals(name)) { label = info[0]; break; }
                }
                out.add(new Entry(label, label, null, name, bin.length(), true));
            }
        }
        return out;
    }

    public static List<Entry> fetchFromRepo(File dir) throws Exception {
        HttpURLConnection conn = openWithRedirects(HF_TREE_URL, 10_000, 20_000);
        StringBuilder sb = new StringBuilder();
        try (BufferedReader br = new BufferedReader(new InputStreamReader(conn.getInputStream()))) {
            String line;
            while ((line = br.readLine()) != null) sb.append(line);
        } finally {
            conn.disconnect();
        }

        JSONArray arr = new JSONArray(sb.toString());
        Map<String, Entry> byCtx = new LinkedHashMap<>();
        List<Entry> unknown = new ArrayList<>();
        Map<String, Entry> knownFound = new HashMap<>();

        for (int i = 0; i < arr.length(); i++) {
            JSONObject obj = arr.getJSONObject(i);
            String path = obj.optString("path", "");
            long size = obj.optLong("size", 0);
            if (!path.endsWith("/big_driving_supercombo.onnx") || size < 200_000_000L) continue;
            String prefix = path.length() >= 8 ? path.substring(0, 8) : path;
            String[] known = KNOWN.get(prefix);
            String display = known != null ? known[0] : ("Checkpoint " + prefix);
            String ctxName = known != null ? known[1] : ("model_" + prefix + "_htp_ctx.onnx");
            boolean compiled = isCompiledOnDisk(dir, ctxName);
            Entry e = new Entry(prefix, display, path, ctxName, size, compiled);
            if (known != null) knownFound.put(prefix, e);
            else unknown.add(e);
        }

        // Order known newest-first, then any newly published checkpoints from commaai!
        for (String prefix : KNOWN.keySet()) {
            if (knownFound.containsKey(prefix)) {
                Entry e = knownFound.get(prefix);
                byCtx.put(e.ctxFileName, e);
            }
        }
        Collections.sort(unknown, (a, b) -> a.id.compareTo(b.id));
        for (Entry e : unknown) byCtx.put(e.ctxFileName, e);

        // Include any local-only compiled models not in HF listing
        for (Entry loc : loadLocalOnly(dir)) {
            if (!byCtx.containsKey(loc.ctxFileName)) byCtx.put(loc.ctxFileName, loc);
        }
        List<Entry> result = new ArrayList<>(byCtx.values());
        android.util.Log.i("BigModelHTP", "Catalog refreshed from Hugging Face: " + result.size() + " models");
        return result;
    }
}
