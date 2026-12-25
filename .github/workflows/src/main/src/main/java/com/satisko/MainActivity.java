package com.satisko;
import android.app.Activity;
import android.content.Intent;
import android.graphics.*;
import android.media.MediaMetadataRetriever;
import android.net.Uri;
import android.os.*;
import android.view.WindowManager;
import android.widget.*;
import java.io.*;
import java.util.*;

public class MainActivity extends Activity {
    static class Data implements Serializable {
        private static final long serialVersionUID = 1L;
        Net net = new Net();
        ArrayList<float[][]> vids = new ArrayList<>();
        ArrayList<String> caps = new ArrayList<>();
    }
    Data data = new Data();
    LinearLayout list;
    TextView status;
    EditText prompt;
    ImageView result;
    Button trainBtn;
    final ArrayList<EditText> edits = new ArrayList<>();
    final Handler handler = new Handler(Looper.getMainLooper());
    float[][] playing;
    float[] photo;
    ImageView photoView;
    int frame;
    volatile boolean training;
    Thread worker;

    @Override protected void onCreate(Bundle state) {
        super.onCreate(state);
        try (ObjectInputStream in = new ObjectInputStream(new BufferedInputStream(openFileInput("model.bin")))) {
            data = (Data) in.readObject();
        } catch (Exception e) { /* ilk açılış */ }
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(40, 40, 40, 200);
        button(root, "1) Çöp adam videosu ekle", () -> {
            if (busy()) { toast("Önce işlem bitsin"); return; }
            Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT).setType("video/*");
            i.addCategory(Intent.CATEGORY_OPENABLE);
            i.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
            startActivityForResult(i, 1);
        });
        list = new LinearLayout(this);
        list.setOrientation(LinearLayout.VERTICAL);
        root.addView(list);
        trainBtn = button(root, "2) Eğitimi başlat", this::toggle);
        status = new TextView(this);
        root.addView(status);
        button(root, "3) Galeriden fotoğraf seç", () -> {
            if (busy()) { toast("Önce eğitimi durdur"); return; }
            Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT).setType("image/*");
            i.addCategory(Intent.CATEGORY_OPENABLE);
            startActivityForResult(i, 3);
        });
        photoView = new ImageView(this);
        root.addView(photoView, new LinearLayout.LayoutParams(300, 300));
        prompt = new EditText(this);
        prompt.setHint("Prompt yaz");
        root.addView(prompt);
        button(root, "4) Video üret", () -> {
            if (busy()) { toast("Önce eğitimi durdur"); return; }
            if (photo == null) { toast("Önce fotoğraf seç"); return; }
            String p = prompt.getText().toString();
            if (data.net.steps == 0) { toast("Model henüz eğitilmedi"); return; }
            if (data.net.tokens(p, false).length == 0) { toast("Bu kelimeler eğitimde yok"); return; }
            long seed = System.nanoTime();
            status.setText("Üretiliyor...");
            worker = new Thread(() -> {
                float[][] v = data.net.sample(p, photo, seed);
                runOnUiThread(() -> { playing = v; status.setText("Bitti"); });
            });
            worker.start();
        });
        result = new ImageView(this);
        root.addView(result, new LinearLayout.LayoutParams(800, 800));
        button(root, "Videoyu kaydet (GIF)", () -> {
            if (playing == null) { toast("Önce video üret"); return; }
            Intent i = new Intent(Intent.ACTION_CREATE_DOCUMENT).setType("image/gif");
            i.addCategory(Intent.CATEGORY_OPENABLE);
            i.putExtra(Intent.EXTRA_TITLE, "video.gif");
            startActivityForResult(i, 2);
        });
        button(root, "Modeli sıfırla", () -> {
            if (busy()) return;
            data.net = new Net();
            save();
            status.setText("Model sıfırlandı");
        });
        ScrollView scroll = new ScrollView(this);
        scroll.setFitsSystemWindows(true);
        scroll.addView(root);
        setContentView(scroll);
        refresh();
        play();
    }

    void play() {
        if (playing != null) show(result, playing[frame++ % Net.F]);
        handler.postDelayed(this::play, 140);
    }

    boolean busy() { return training || (worker != null && worker.isAlive()); }
    void toast(String s) { Toast.makeText(this, s, Toast.LENGTH_LONG).show(); }

    Button button(LinearLayout parent, String text, Runnable action) {
        Button b = new Button(this);
        b.setText(text);
        b.setOnClickListener(v -> action.run());
        parent.addView(b);
        return b;
    }

    void show(ImageView view, float[] img) {
        int W = 256, S = Net.S;
        int[] px = new int[W * W];
        for (int y = 0; y < W; y++)
            for (int x = 0; x < W; x++) {
                float fx = Math.max(0, Math.min(S - 1, (x + .5f) * S / W - .5f));
                float fy = Math.max(0, Math.min(S - 1, (y + .5f) * S / W - .5f));
                int x0 = (int) fx, y0 = (int) fy, x1 = Math.min(S - 1, x0 + 1), y1 = Math.min(S - 1, y0 + 1);
                float ax = fx - x0, ay = fy - y0;
                float v = (img[y0 * S + x0] * (1 - ax) + img[y0 * S + x1] * ax) * (1 - ay)
                        + (img[y1 * S + x0] * (1 - ax) + img[y1 * S + x1] * ax) * ay;
                int g = Math.max(0, Math.min(255, (int) (127.5f - v * 500)));
                px[y * W + x] = Color.rgb(g, g, g);
            }
        view.setImageBitmap(Bitmap.createBitmap(px, W, W, Bitmap.Config.ARGB_8888));
    }

    void refresh() {
        list.removeAllViews();
        edits.clear();
        for (int i = 0; i < data.vids.size(); i++) {
            final int n = i;
            ImageView v = new ImageView(this);
            show(v, data.vids.get(i)[0]);
            v.setOnClickListener(x -> playing = data.vids.get(n));
            v.setOnLongClickListener(x -> {
                if (busy()) return true;
                readCaps();
                data.vids.remove(n);
                data.caps.remove(n);
                save();
                refresh();
                return true;
            });
            list.addView(v, new LinearLayout.LayoutParams(300, 300));
            EditText e = new EditText(this);
            e.setHint("Bu videonun promtu (silmek için resme uzun bas)");
            e.setText(data.caps.get(i));
            list.addView(e);
            edits.add(e);
        }
    }

    void readCaps() {
        for (int i = 0; i < edits.size(); i++) data.caps.set(i, edits.get(i).getText().toString());
    }

    synchronized void save() {
        File tmp = new File(getFilesDir(), "model.tmp");
        try (ObjectOutputStream out = new ObjectOutputStream(new BufferedOutputStream(new FileOutputStream(tmp)))) {
            out.writeObject(data);
        } catch (IOException e) { return; }
        tmp.renameTo(new File(getFilesDir(), "model.bin"));
    }

    void toggle() {
        if (training) { training = false; return; }
        if (busy()) return;
        readCaps();
        if (data.vids.isEmpty()) { toast("Önce video ekle"); return; }
        List<int[]> toks = new ArrayList<>();
        for (String c : data.caps) {
            int[] t = data.net.tokens(c, true);
            if (t.length == 0) { toast("Her videonun altına promt yaz"); return; }
            toks.add(t);
        }
        training = true;
        trainBtn.setText("Eğitimi durdur");
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        worker = new Thread(() -> {
            android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_BACKGROUND);
            for (int i = 1; i <= 60000 && training; i++) {
                float loss = data.net.train(data.vids, toks);
                if (i % 20 == 0) {
                    String s = "Adım " + data.net.steps + "  hata " + String.format("%.4f", loss);
                    runOnUiThread(() -> status.setText(s));
                }
                if (i % 500 == 0) {
                    save();
                    float[][] v = data.net.sample(data.caps.get(0), data.vids.get(0)[0], 1);
                    runOnUiThread(() -> playing = v);
                }
                SystemClock.sleep(3);
            }
            save();
            training = false;
            runOnUiThread(() -> {
                trainBtn.setText("2) Eğitimi başlat");
                getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
            });
        });
        worker.start();
    }

    static boolean[] ink(Bitmap b) {
        int w = b.getWidth(), h = b.getHeight();
        int[] px = new int[w * h];
        b.getPixels(px, 0, w, 0, 0, w, h);
        float[] lum = new float[w * h];
        double mean = 0;
        for (int i = 0; i < px.length; i++) {
            int c = px[i];
            float a = Color.alpha(c) / 255f;
            lum[i] = a * (.3f * Color.red(c) + .6f * Color.green(c) + .1f * Color.blue(c)) + (1 - a) * 255;
            mean += lum[i] / (double) px.length;
        }
        boolean[] ink = new boolean[w * h];
        for (int i = 0; i < px.length; i++) ink[i] = lum[i] < mean * .7;
        return ink;
    }

    float[] readPhoto(Uri uri) {
        try {
            Bitmap b = ImageDecoder.decodeBitmap(ImageDecoder.createSource(getContentResolver(), uri), (dec, info, src) -> {
                dec.setAllocator(ImageDecoder.ALLOCATOR_SOFTWARE);
                float k = Math.min(1f, 400f / Math.max(info.getSize().getWidth(), info.getSize().getHeight()));
                dec.setTargetSize(Math.max(1, (int) (info.getSize().getWidth() * k)), Math.max(1, (int) (info.getSize().getHeight() * k)));
            });
            float[][] p = Net.prepare(new boolean[][]{ink(b)}, b.getWidth(), b.getHeight());
            return p == null ? null : p[0];
        } catch (IOException e) { return null; }
    }

    float[][] readVideo(Uri uri) {
        try {
            MediaMetadataRetriever m = new MediaMetadataRetriever();
            m.setDataSource(this, uri);
            long ms = Long.parseLong(m.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION));
            boolean[][] ink = new boolean[Net.F][];
            int w = 0, h = 0;
            for (int f = 0; f < Net.F; f++) {
                Bitmap b = m.getScaledFrameAtTime(ms * 1000 * f / Net.F, MediaMetadataRetriever.OPTION_CLOSEST, 400, 400);
                w = b.getWidth();
                h = b.getHeight();
                ink[f] = ink(b);
            }
            m.release();
            return Net.prepare(ink, w, h);
        } catch (Exception e) { return null; }
    }

    @Override protected void onActivityResult(int code, int res, Intent d) {
        if (res != RESULT_OK || d == null) return;
        Uri uri = d.getData();
        if (code == 2) {
            try (OutputStream o = getContentResolver().openOutputStream(uri)) {
                o.write(Net.gif(playing));
                toast("Kaydedildi");
            } catch (IOException e) { toast("Kaydedilemedi"); }
            return;
        }
        if (code == 3) {
            float[] p = readPhoto(uri);
            if (p == null) { toast("Fotoğraf okunamadı veya çizgi yok"); return; }
            photo = p;
            show(photoView, p);
            return;
        }
        ArrayList<Uri> uris = new ArrayList<>();
        if (d.getClipData() != null)
            for (int i = 0; i < d.getClipData().getItemCount(); i++) uris.add(d.getClipData().getItemAt(i).getUri());
        else uris.add(uri);
        status.setText("Videolar okunuyor...");
        worker = new Thread(() -> {
            ArrayList<float[][]> found = new ArrayList<>();
            for (Uri u : uris) {
                float[][] v = readVideo(u);
                if (v != null) found.add(v);
            }
            runOnUiThread(() -> {
                readCaps();
                for (float[][] v : found) { data.vids.add(v); data.caps.add(prompt.getText().toString()); }
                save();
                refresh();
                status.setText(found.size() + " / " + uris.size() + " video eklendi");
            });
        });
        worker.start();
    }

    @Override protected void onPause() {
        super.onPause();
        if (!busy()) { readCaps(); save(); }
    }
}
