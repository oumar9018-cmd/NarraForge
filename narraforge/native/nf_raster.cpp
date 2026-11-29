// NARRAFORGE Native C++17 CPU Rendering Kernel (MIT License)
// Provides cache-friendly Z-buffered 3D triangle rasterization, multi-mode
// compositing, and single-pass vignette + deterministic film grain.

#include <algorithm>
#include <cmath>
#include <cstdint>

extern "C" {

static inline uint8_t clamp_u8(float v) {
    if (v <= 0.0f) return 0;
    if (v >= 255.0f) return 255;
    return static_cast<uint8_t>(v + 0.5f);
}

static inline float edge_fn(float ax, float ay, float bx, float by, float cx, float cy) {
    return (cx - ax) * (by - ay) - (cy - ay) * (bx - ax);
}

// Rasterize N screen-space triangles with Z-buffer depth test into RGBA8 buffer.
// tris_xy:  [N * 6] -> (x0, y0, x1, y1, x2, y2)
// tris_z:   [N * 3] -> (z0, z1, z2)
// tris_col: [N * 4] -> (r, g, b, a) in 0..255
void nf_rasterize_triangles(
    uint8_t* rgba,
    float* zbuf,
    int width,
    int height,
    const float* tris_xy,
    const float* tris_z,
    const uint8_t* tris_col,
    int num_tris
) {
    for (int t = 0; t < num_tris; ++t) {
        const float x0 = tris_xy[t * 6 + 0];
        const float y0 = tris_xy[t * 6 + 1];
        const float x1 = tris_xy[t * 6 + 2];
        const float y1 = tris_xy[t * 6 + 3];
        const float x2 = tris_xy[t * 6 + 4];
        const float y2 = tris_xy[t * 6 + 5];

        const float area = edge_fn(x0, y0, x1, y1, x2, y2);
        if (std::fabs(area) < 1e-5f) continue;
        const float inv_area = 1.0f / area;

        const float z0 = tris_z[t * 3 + 0];
        const float z1 = tris_z[t * 3 + 1];
        const float z2 = tris_z[t * 3 + 2];

        const uint8_t cr = tris_col[t * 4 + 0];
        const uint8_t cg = tris_col[t * 4 + 1];
        const uint8_t cb = tris_col[t * 4 + 2];
        const uint8_t ca = tris_col[t * 4 + 3];
        const float alpha = ca / 255.0f;

        int min_x = std::max(0, static_cast<int>(std::floor(std::min({x0, x1, x2}))));
        int max_x = std::min(width - 1, static_cast<int>(std::ceil(std::max({x0, x1, x2}))));
        int min_y = std::max(0, static_cast<int>(std::floor(std::min({y0, y1, y2}))));
        int max_y = std::min(height - 1, static_cast<int>(std::ceil(std::max({y0, y1, y2}))));

        for (int y = min_y; y <= max_y; ++y) {
            const float py = static_cast<float>(y) + 0.5f;
            for (int x = min_x; x <= max_x; ++x) {
                const float px = static_cast<float>(x) + 0.5f;
                float w0 = edge_fn(x1, y1, x2, y2, px, py);
                float w1 = edge_fn(x2, y2, x0, y0, px, py);
                float w2 = edge_fn(x0, y0, x1, y1, px, py);

                bool inside = (area > 0.0f) ? (w0 >= 0.0f && w1 >= 0.0f && w2 >= 0.0f)
                                            : (w0 <= 0.0f && w1 <= 0.0f && w2 <= 0.0f);
                if (!inside) continue;

                w0 *= inv_area;
                w1 *= inv_area;
                w2 *= inv_area;
                const float z = w0 * z0 + w1 * z1 + w2 * z2;

                const int idx = y * width + x;
                if (z < zbuf[idx]) {
                    zbuf[idx] = z;
                    uint8_t* dst = rgba + idx * 4;
                    if (ca == 255) {
                        dst[0] = cr;
                        dst[1] = cg;
                        dst[2] = cb;
                        dst[3] = 255;
                    } else {
                        const float inv_a = 1.0f - alpha;
                        dst[0] = clamp_u8(cr * alpha + dst[0] * inv_a);
                        dst[1] = clamp_u8(cg * alpha + dst[1] * inv_a);
                        dst[2] = clamp_u8(cb * alpha + dst[2] * inv_a);
                        dst[3] = clamp_u8(ca + dst[3] * inv_a);
                    }
                }
            }
        }
    }
}

// Fast multi-mode layer compositor (blend_mode: 0=normal, 1=multiply, 2=screen, 3=overlay, 4=add)
void nf_composite_layer(
    uint8_t* dst,
    const uint8_t* src,
    int num_pixels,
    float opacity,
    int blend_mode
) {
    for (int i = 0; i < num_pixels; ++i) {
        const int off = i * 4;
        const float sa = (src[off + 3] / 255.0f) * opacity;
        if (sa <= 1e-5f) continue;

        const float sr = src[off + 0] / 255.0f;
        const float sg = src[off + 1] / 255.0f;
        const float sb = src[off + 2] / 255.0f;

        const float dr = dst[off + 0] / 255.0f;
        const float dg = dst[off + 1] / 255.0f;
        const float db = dst[off + 2] / 255.0f;

        float br = sr, bg = sg, bb = sb;
        if (blend_mode == 1) { // multiply
            br = dr * sr; bg = dg * sg; bb = db * sb;
        } else if (blend_mode == 2) { // screen
            br = 1.0f - (1.0f - dr) * (1.0f - sr);
            bg = 1.0f - (1.0f - dg) * (1.0f - sg);
            bb = 1.0f - (1.0f - db) * (1.0f - sb);
        } else if (blend_mode == 3) { // overlay
            br = dr < 0.5f ? (2.0f * dr * sr) : (1.0f - 2.0f * (1.0f - dr) * (1.0f - sr));
            bg = dg < 0.5f ? (2.0f * dg * sg) : (1.0f - 2.0f * (1.0f - dg) * (1.0f - sg));
            bb = db < 0.5f ? (2.0f * db * sb) : (1.0f - 2.0f * (1.0f - db) * (1.0f - sb));
        } else if (blend_mode == 4) { // add
            br = std::min(1.0f, dr + sr);
            bg = std::min(1.0f, dg + sg);
            bb = std::min(1.0f, db + sb);
        }

        const float inv_sa = 1.0f - sa;
        dst[off + 0] = clamp_u8((br * sa + dr * inv_sa) * 255.0f);
        dst[off + 1] = clamp_u8((bg * sa + dg * inv_sa) * 255.0f);
        dst[off + 2] = clamp_u8((bb * sa + db * inv_sa) * 255.0f);
        dst[off + 3] = 255;
    }
}

// Single-pass vignette + deterministic xorshift64* film grain
void nf_apply_vignette_grain(
    uint8_t* rgba,
    int width,
    int height,
    float vignette_strength,
    float grain_strength,
    uint64_t seed
) {
    uint64_t state = seed ? seed : 0x9E3779B97F4A7C15ULL;
    const float cx = width * 0.5f;
    const float cy = height * 0.5f;
    const float inv_cx = 1.0f / std::max(cx, 1.0f);
    const float inv_cy = 1.0f / std::max(cy, 1.0f);

    for (int y = 0; y < height; ++y) {
        const float dy = (y - cy) * inv_cy;
        const float dy2 = dy * dy;
        for (int x = 0; x < width; ++x) {
            const float dx = (x - cx) * inv_cx;
            const float dist2 = dx * dx + dy2;
            const float vig = std::max(0.15f, 1.0f - vignette_strength * dist2 * 0.55f);

            float g = 0.0f;
            if (grain_strength > 0.0f) {
                state ^= state >> 12;
                state ^= state << 25;
                state ^= state >> 27;
                const uint64_t r = state * 0x2545F4914F6CDD1DULL;
                const float u = static_cast<float>((r >> 40) & 0xFFFFFF) / 16777216.0f;
                g = (u - 0.5f) * 2.0f * grain_strength * 255.0f;
            }

            uint8_t* p = rgba + (y * width + x) * 4;
            p[0] = clamp_u8(p[0] * vig + g);
            p[1] = clamp_u8(p[1] * vig + g);
            p[2] = clamp_u8(p[2] * vig + g);
        }
    }
}

} // extern "C"
