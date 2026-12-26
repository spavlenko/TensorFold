// Ling Metal ops: clamped SwiGLU, block-128 FP8 E4M3 dequant, and lossless BF16 MoE.
#include <metal_stdlib>
using namespace metal;

// Clamped SwiGLU on bf16 gate & up projections: matches inclusionAI SwigluStepAndMul and ling/cpu_forward.zig.
kernel void tf_ling_swiglu(device const bfloat* gate [[buffer(0)]], device const bfloat* up [[buffer(1)]],
                           device bfloat* out [[buffer(2)]], constant uint& count [[buffer(3)]],
                           constant float& limit [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
  if (gid >= count) return;
  const float g = float(gate[gid]);
  float u = float(up[gid]);
  const float e = precise::exp(-abs(g));
  float silu = float(bfloat((g < 0.0f ? g * e : g) / (1.0f + e)));
  if (limit > 0.0f) {
    silu = min(silu, limit);
    u = clamp(u, -limit, limit);
  }
  out[gid] = bfloat(silu * u);
}

inline float ling_e4m3_to_f32(uchar b) {
  const uint sign = (uint(b) & 0x80u) << 24;
  const uint exp4 = (uint(b) >> 3) & 0xFu;
  const uint man3 = uint(b) & 0x7u;
  if (exp4 == 0u) {
    if (man3 == 0u) return as_type<float>(sign);
    const float mag = float(man3) * 0.001953125f;
    return sign ? -mag : mag;
  }
  if (exp4 == 15u && man3 == 7u) return NAN;
  const uint exp8 = exp4 + 120u;
  return as_type<float>(sign | (exp8 << 23) | (man3 << 20));
}

struct Fp8DequantArgs {
  uint rows, cols, scale_cols;
};

// Block-128x128 FP8 E4M3 -> BF16 row-major dequantization at load time.
kernel void tf_ling_fp8_dequant(device const uchar* w [[buffer(0)]], device const float* s [[buffer(1)]],
                                device bfloat* out [[buffer(2)]], constant Fp8DequantArgs& a [[buffer(3)]],
                                uint2 gid [[thread_position_in_grid]]) {
  const uint col = gid.x, row = gid.y;
  if (row >= a.rows || col >= a.cols) return;
  const float sc = s[(row >> 7) * a.scale_cols + (col >> 7)];
  out[ulong(row) * a.cols + col] = bfloat(ling_e4m3_to_f32(w[ulong(row) * a.cols + col]) * sc);
}

// BF16 routed expert descriptors (for synthetic / BF16 parity tests).
struct LingBf16Expert {
  const device bfloat* gate;
  const device bfloat* up;
  const device bfloat* down;
};

struct LingBf16MoeArgs {
  uint rows, hidden, inter, num_experts, top_k, has_shared;
  float limit;
};

// Gate/up sums of one column for N rows that picked the same expert.
template <uint N>
inline void ling_bf16_moe_cols(const device bfloat* x, const device bfloat* wg, const device bfloat* wu,
                               const thread uint* pairs, device bfloat* act, constant LingBf16MoeArgs& a, uint col,
                               uint lane) {
  const device bfloat* xr[N];
  float ag[N], au[N];
  for (uint r = 0u; r < N; ++r) {
    xr[r] = x + ulong(pairs[r] / a.top_k) * a.hidden;
    ag[r] = au[r] = 0.0f;
  }
  for (uint k = lane; k < a.hidden; k += 32u) {
    const float g = float(wg[k]), u = float(wu[k]);
    for (uint r = 0u; r < N; ++r) {
      const float xv = float(xr[r][k]);
      ag[r] = fma(xv, g, ag[r]);
      au[r] = fma(xv, u, au[r]);
    }
  }
  for (uint r = 0u; r < N; ++r) {
    const float gv = float(bfloat(simd_sum(ag[r])));
    float uv = float(bfloat(simd_sum(au[r])));
    if (lane != 0u) continue;
    const float e = precise::exp(-abs(gv));
    float silu = float(bfloat((gv < 0.0f ? gv * e : gv) / (1.0f + e)));
    if (a.limit > 0.0f) {
      silu = min(silu, a.limit);
      uv = clamp(uv, -a.limit, a.limit);
    }
    act[ulong(pairs[r]) * a.inter + col] = bfloat(silu * uv);
  }
}

// BF16 expert gate/up + clamped SwiGLU, 4 columns a group; a window's first pair of an expert takes the others too.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_bf16_moe_gu(
    const device bfloat* x [[buffer(0)]],
    const device LingBf16Expert* desc [[buffer(1)]],
    const device int* picks [[buffer(2)]],
    device bfloat* act [[buffer(3)]],
    constant LingBf16MoeArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
  const uint pair = tg.y, all = a.rows * a.top_k;
  const uint col = tg.x * 4u + sg;
  if (pair >= all || col >= a.inter) return;
  const int eid = picks[pair];
  if (eid < 0 || uint(eid) >= a.num_experts) {
    if (lane == 0u) act[ulong(pair) * a.inter + col] = bfloat(0.0f);
    return;
  }
  const bool window = a.rows <= 16u;
  if (window) for (uint p = 0u; p < pair; ++p) if (picks[p] == eid) return;
  const device bfloat* wg = desc[uint(eid)].gate + ulong(col) * a.hidden;
  const device bfloat* wu = desc[uint(eid)].up + ulong(col) * a.hidden;
  uint pairs[4], n = 0u;
  for (uint p = pair; p < all; ++p) {
    if (picks[p] == eid) pairs[n++] = p;
    if (n == 4u) { ling_bf16_moe_cols<4>(x, wg, wu, pairs, act, a, col, lane); n = 0u; }
    if (!window) break;
  }
  if (n == 3u) ling_bf16_moe_cols<3>(x, wg, wu, pairs, act, a, col, lane);
  else if (n == 2u) ling_bf16_moe_cols<2>(x, wg, wu, pairs, act, a, col, lane);
  else if (n == 1u) ling_bf16_moe_cols<1>(x, wg, wu, pairs, act, a, col, lane);
}

// BF16 routed expert down + weighted sum + ungated shared add.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_bf16_moe_down_combine(
    const device bfloat* act [[buffer(0)]],
    const device LingBf16Expert* desc [[buffer(1)]],
    const device int* picks [[buffer(2)]],
    const device float* weights [[buffer(3)]],
    const device bfloat* shared_out [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant LingBf16MoeArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
  const uint row = tg.x;
  const uint col = tg.y * 4u + sg;
  if (row >= a.rows || col >= a.hidden) return;
  float sum = 0.0f;
  const ulong pair_base = ulong(row) * a.top_k;
  for (uint s = 0u; s < a.top_k; ++s) {
    const ulong pair = pair_base + s;
    const int eid = picks[pair];
    if (eid < 0 || uint(eid) >= a.num_experts) continue;
    const device bfloat* ar = act + pair * a.inter;
    const device bfloat* wd = desc[uint(eid)].down + ulong(col) * a.inter;
    float acc = 0.0f;
    for (uint k = lane; k < a.inter; k += 32u) acc = fma(float(ar[k]), float(wd[k]), acc);
    acc = simd_sum(acc);
    if (lane == 0u) sum += float(bfloat(acc)) * weights[pair];
  }
  if (lane == 0u) {
    bfloat y = bfloat(sum);
    if (a.has_shared != 0u) y = bfloat(float(y) + float(shared_out[ulong(row) * a.hidden + col]));
    out[ulong(row) * a.hidden + col] = y;
  }
}
