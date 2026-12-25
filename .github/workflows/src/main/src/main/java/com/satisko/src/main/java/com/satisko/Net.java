package com.satisko;
import java.util.*;
import java.io.*;

public class Net implements Serializable {
    private static final long serialVersionUID = 3L;
    public static final int S = 32, N = S * S, F = 8;
    static final int E = 32, H = 256, V = 200, IN = N + 16 + E + 8 + N, B = 8;

    static class P implements Serializable {
        private static final long serialVersionUID = 2L;
        float[] v, g, m, s;
        P(int n, double scale, Random r) {
            v = new float[n]; g = new float[n]; m = new float[n]; s = new float[n];
            for (int i = 0; i < n; i++) v[i] = (float) (r.nextGaussian() * scale);
        }
        void step(float lr, float c1, float c2) {
            for (int i = 0; i < v.length; i++) {
                v[i] *= 1 - lr * .05f;
                m[i] = .9f * m[i] + .1f * g[i];
                s[i] = .999f * s[i] + .001f * g[i] * g[i];
                v[i] -= lr * (m[i] / c1) / ((float) Math.sqrt(s[i] / c2) + 1e-8f);
                g[i] = 0;
            }
        }
    }

    final Random r = new Random();
    final P emb = new P(V * E, 1, r);
    final P w1 = new P(H * IN, 1 / Math.sqrt(IN), r), b1 = new P(H, 0, r);
    final P w2 = new P(H * H, 1 / Math.sqrt(H), r), b2 = new P(H, 0, r);
    final P w3 = new P(N * H, .1 / Math.sqrt(H), r), b3 = new P(N, 0, r);
    final HashMap<String, Integer> words = new HashMap<>();
    public int steps = 0;
    final float[] in = new float[IN], z1 = new float[H], h1 = new float[H],
            z2 = new float[H], h2 = new float[H], out = new float[N];

    public int[] tokens(String text, boolean add) {
        ArrayList<Integer> l = new ArrayList<>();
        for (String w : text.toLowerCase(new Locale("tr")).split("[^\\p{L}\\p{N}]+")) {
            if (w.isEmpty()) continue;
            if (add && !words.containsKey(w) && words.size() < V) words.put(w, words.size());
            if (words.containsKey(w)) l.add(words.get(w));
        }
        int[] a = new int[l.size()];
        for (int i = 0; i < a.length; i++) a[i] = l.get(i);
        return a;
    }

    static double abar(double u) { double c = Math.cos((u + .008) / 1.008 * Math.PI / 2); return c * c; }
    static float sig(float z) { return (float) (1 / (1 + Math.exp(-z))); }
    static float dsilu(float z) { float s = sig(z); return s + z * s * (1 - s); }

    static void linear(P w, P b, float[] x, float[] y) {
        for (int i = 0, k = 0; i < y.length; i++) {
            float sum = b.v[i];
            for (int j = 0; j < x.length; j++) sum += w.v[k++] * x[j];
            y[i] = sum;
        }
    }

    static void back(P w, P b, float[] x, float[] dy, float[] dx) {
        for (int i = 0; i < dy.length; i++) {
            float d = dy[i];
            b.g[i] += d;
            for (int j = 0, k = i * x.length; j < x.length; j++, k++) {
                w.g[k] += d * x[j];
                dx[j] += d * w.v[k];
            }
        }
    }

    // x: gürültülü kare, photo: başlangıç fotoğrafı. Ağ, fotoğraftaki DEĞİŞİMİ öğrenir.
    void forward(float[] x, double u, int[] tok, int frame, float[] photo) {
        System.arraycopy(x, 0, in, 0, N);
        for (int i = 0; i < 8; i++) {
            double f = u * Math.pow(2, i) * Math.PI / 2;
            in[N + 2 * i] = (float) Math.sin(f);
            in[N + 2 * i + 1] = (float) Math.cos(f);
        }
        Arrays.fill(in, N + 16, N + 16 + E, 0);
        for (int t : tok)
            for (int k = 0; k < E; k++) in[N + 16 + k] += 2 * emb.v[t * E + k] / (float) Math.sqrt(tok.length);
        for (int k = 0; k < 4; k++) {
            double a = 2 * Math.PI * (k + 1) * frame / F;
            in[N + 16 + E + 2 * k] = 3 * (float) Math.sin(a);
            in[N + 16 + E + 2 * k + 1] = 3 * (float) Math.cos(a);
        }
        System.arraycopy(photo, 0, in, N + 16 + E + 8, N);
        linear(w1, b1, in, z1);
        for (int i = 0; i < H; i++) h1[i] = z1[i] * sig(z1[i]);
        linear(w2, b2, h1, z2);
        for (int i = 0; i < H; i++) h2[i] = z2[i] * sig(z2[i]) + h1[i];
        linear(w3, b3, h2, out);
        for (int i = 0; i < N; i++) out[i] += photo[i];
    }

    public float train(List<float[][]> vids, List<int[]> toks) {
        float loss = 0;
        float[] xt = new float[N], d = new float[N];
        for (int b = 0; b < B; b++) {
            int n = r.nextInt(vids.size()), frame = 1 + r.nextInt(F - 1);
            int dx = r.nextInt(5) - 2, dy = r.nextInt(5) - 2;
            float[] photo = shift(vids.get(n)[0], dx, dy), x0 = shift(vids.get(n)[frame], dx, dy);
            double u = r.nextDouble(), a = abar(u);
            for (int i = 0; i < N; i++) xt[i] = (float) (Math.sqrt(a) * x0[i] + Math.sqrt(1 - a) * r.nextGaussian());
            int[] tok = r.nextInt(10) == 0 ? new int[0] : toks.get(n);
            forward(xt, u, tok, frame, photo);
            for (int i = 0; i < N; i++) {
                float e = out[i] - x0[i];
                loss += e * e / (N * B);
                d[i] = e / B;
            }
            float[] dh = new float[H], d2 = new float[H], d1 = new float[H], dIn = new float[IN];
            back(w3, b3, h2, d, dh);
            for (int i = 0; i < H; i++) d2[i] = dh[i] * dsilu(z2[i]);
            back(w2, b2, h1, d2, dh);
            for (int i = 0; i < H; i++) d1[i] = dh[i] * dsilu(z1[i]);
            back(w1, b1, in, d1, dIn);
            for (int t : tok)
                for (int k = 0; k < E; k++) emb.g[t * E + k] += 2 * dIn[N + 16 + k] / (float) Math.sqrt(tok.length);
        }
        steps++;
        float c1 = (float) (1 - Math.pow(.9, steps)), c2 = (float) (1 - Math.pow(.999, steps));
        float lr = steps < 40000 ? .001f : .0004f;
        for (P p : new P[]{emb, w1, b1, w2, b2, w3, b3}) p.step(lr, c1, c2);
        return loss;
    }

    static float[] shift(float[] src, int dx, int dy) {
        float[] o = new float[N];
        for (int y = 0; y < S; y++)
            for (int x = 0; x < S; x++) {
                int sx = x - dx, sy = y - dy;
                o[y * S + x] = sx < 0 || sy < 0 || sx >= S || sy >= S ? -1 : src[sy * S + sx];
            }
        return o;
    }

    // Fotoğraf + prompt -> 8 karelik video. İlk kare fotoğrafın kendisi.
    public float[][] sample(String prompt, float[] photo, long seed) {
        int[] tok = tokens(prompt, false);
        float[][] video = new float[F][N];
        video[0] = photo.clone();
        float[] c = new float[N];
        for (int f = 1; f < F; f++) {
            Random g = new Random(seed);
            float[] x = video[f];
            for (int i = 0; i < N; i++) x[i] = (float) g.nextGaussian();
            for (int s = 20; s > 0; s--) {
                double u = s / 20.0, a = abar(u), next = abar((s - 1) / 20.0);
                forward(x, u, tok, f, photo);
                System.arraycopy(out, 0, c, 0, N);
                forward(x, u, new int[0], f, photo);
                for (int i = 0; i < N; i++) {
                    double x0 = Math.max(-1, Math.min(1, out[i] + 1.5 * (c[i] - out[i])));
                    double eps = (x[i] - Math.sqrt(a) * x0) / Math.sqrt(1 - a);
                    x[i] = (float) (Math.sqrt(next) * x0 + Math.sqrt(1 - next) * eps);
                }
            }
        }
        return video;
    }

    // İlk kareye göre kırpar (fotoğraf ve video aynı ölçekte olur). +1 siyah, -1 beyaz.
    public static float[][] prepare(boolean[][] ink, int w, int h) {
        int l = w, t = h, rr = -1, bb = -1;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                if (ink[0][y * w + x]) { l = Math.min(l, x); rr = Math.max(rr, x); t = Math.min(t, y); bb = Math.max(bb, y); }
        if (rr < 0) return null;
        float side = Math.max(rr - l, bb - t) * 1.4f + 1, ox = (l + rr - side) / 2, oy = (t + bb - side) / 2;
        float area = (side / S) * (side / S);
        float[][] video = new float[ink.length][N];
        for (int f = 0; f < ink.length; f++) {
            float[] count = new float[N];
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++) {
                    float px = (x - ox) * S / side, py = (y - oy) * S / side;
                    if (ink[f][y * w + x] && px >= 0 && py >= 0 && px < S && py < S) count[(int) py * S + (int) px]++;
                }
            for (int i = 0; i < N; i++) video[f][i] = Math.min(1, 3 * count[i] / area) * 2 - 1;
        }
        return video;
    }

    // Hareketli GIF yazar (128x128, gri).
    public static byte[] gif(float[][] video) {
        ByteArrayOutputStream o = new ByteArrayOutputStream();
        text(o, "GIF89a");
        bytes(o, 128, 0, 128, 0, 0xF6, 0, 0);
        for (int i = 0; i < 128; i++) bytes(o, i * 255 / 127, i * 255 / 127, i * 255 / 127);
        bytes(o, 0x21, 0xFF, 11);
        text(o, "NETSCAPE2.0");
        bytes(o, 3, 1, 0, 0, 0);
        for (float[] frame : video) {
            bytes(o, 0x21, 0xF9, 4, 0, 14, 0, 0, 0, 0x2C, 0, 0, 0, 0, 128, 0, 128, 0, 0, 7);
            ByteArrayOutputStream d = new ByteArrayOutputStream();
            for (int i = 0; i < 128 * 128; i++) {
                if (i % 100 == 0) d.write(128);
                float v = frame[(i / 128 / 4) * S + (i % 128) / 4];
                d.write(Math.max(0, Math.min(127, (int) ((1 - v) * 63.5f))));
            }
            d.write(129);
            byte[] a = d.toByteArray();
            for (int p = 0; p < a.length; p += 255) {
                int len = Math.min(255, a.length - p);
                o.write(len);
                o.write(a, p, len);
            }
            o.write(0);
        }
        o.write(0x3B);
        return o.toByteArray();
    }
    static void bytes(ByteArrayOutputStream o, int... v) { for (int x : v) o.write(x); }
    static void text(ByteArrayOutputStream o, String s) { for (char c : s.toCharArray()) o.write(c); }
}
