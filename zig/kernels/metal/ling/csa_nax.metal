// Sparse MLA attention of prompt rounds on the tensor units: 64 heads of a row against 16 gathered keys a time.
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// tf_ling_mla_sparse_attend's keys, order and running softmax. Tiles follow a row's picks only. Grid (1, rows).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_mla_sparse_attend_nax(
    const device bfloat* q [[buffer(0)]], const device float* qlat [[buffer(1)]],
    const device LingCsaRow* mrows [[buffer(2)]], const device uint* top_blocks [[buffer(3)]],
    const device uint* top_counts [[buffer(4)]], device float* olat [[buffer(5)]],
    constant LingCsaArgs& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  constexpr uint LAT = 512u, KEY = 576u, BLOCK = KEY * 4u, HEADS = 64u, TILE = 16u;
  threadgroup bfloat keys[TILE * KEY];
  threadgroup float mix[HEADS * TILE], decay[HEADS]; // scores, then weights
  const uint row = tg.y;
  if (row >= a.rows || a.heads != HEADS) return;
  const LingCsaRow mr = mrows[row];
  const uint visible = mr.pos + 1u, complete = visible / a.ratio, picked = top_counts[row];
  const uint blocks = picked > 0u ? picked : complete;
  const uint count = blocks * 4u + (visible - complete * a.ratio), all = (count + 3u) / 4u;
  if (a.ratio != 4u || mr.pos >= a.slot_keys || picked > min(a.budget, complete)) { // bad counts: read nothing
    for (uint i = tid; i < HEADS * LAT; i += 256u) olat[ulong(row) * HEADS * LAT + i] = NAN;
    return;
  }
  const device bfloat* cache = a.mla_cache + ulong(mr.slot) * ulong(a.slot_keys) * KEY;
  const device uint* top = top_blocks + ulong(row) * a.budget;

  using Lat = tensor<device float, dextents<int32_t, 2>, tensor_inline>;
  using Rope = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
  using Keys = tensor<threadgroup bfloat, extents<int32_t, int(KEY), int(TILE)>, tensor_inline>;
  using Mix = tensor<threadgroup float, extents<int32_t, int(TILE), int(HEADS)>, tensor_inline>;
  const device float* q_row = qlat + ulong(row) * HEADS * LAT;
  Lat q_lat(const_cast<device float*>(q_row), dextents<int32_t, 2>(int(LAT), int(HEADS)));
  Rope q_all(const_cast<device bfloat*>(q) + ulong(row) * a.q_stride, dextents<int32_t, 2>(192, int(HEADS)));
  Keys k_all(keys, extents<int32_t, int(KEY), int(TILE)>());
  Mix weights(mix, extents<int32_t, int(TILE), int(HEADS)>());
  auto q_rope = q_all.template slice<64, int(HEADS)>(128, 0);
  auto k_lat = k_all.template slice<int(LAT), int(TILE)>(0, 0);
  auto k_rope = k_all.template slice<64, int(TILE)>(int(LAT), 0);
  auto v_low = k_all.template slice<256, int(TILE)>(0, 0);
  auto v_high = k_all.template slice<256, int(TILE)>(256, 0);
  constexpr auto by_lat = matmul2d_descriptor(int(HEADS), int(TILE), int(LAT), false, true, false,
                                              matmul2d_descriptor::mode::multiply);
  constexpr auto by_rope =
      matmul2d_descriptor(int(HEADS), int(TILE), 64, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto by_mix = matmul2d_descriptor(int(HEADS), 256, int(TILE), false, false, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<by_lat, execution_simdgroups<8>> score_lat;
  matmul2d<by_rope, execution_simdgroups<8>> score_rope;
  matmul2d<by_mix, execution_simdgroups<8>> blend;
  auto low = blend.template get_destination_cooperative_tensor<Mix, decltype(v_low), float>();
  auto high = blend.template get_destination_cooperative_tensor<Mix, decltype(v_high), float>();
  for (ushort i = 0; i < low.get_capacity(); ++i) low[i] = 0.0f;
  for (ushort i = 0; i < high.get_capacity(); ++i) high[i] = 0.0f;

  const uint head = tid / 4u, col = (tid % 4u) * 4u; // a quad holds one head's 16 scores
  float m = -INFINITY, l = 0.0f;
  for (uint first = 0u; first < all; first += TILE / 4u) {
    // 16 bytes a thread at a time; the trailing keys are the last block, and keys past the end are zero
    for (uint u = tid; u < TILE * KEY / 8u; u += 256u) {
      const uint i = first + u / (BLOCK / 8u);
      uint4 part = 0u;
      if (i < all) {
        const uint blk = i == blocks ? complete : (picked > 0u ? top[i] : i);
        const uint at = u % (BLOCK / 8u); // 72 a key
        if (i < blocks && blk >= complete) part = 0x7fc07fc0u; // no such block: NaN keys make the row NaN
        else if (blk * 4u + at / 72u < a.slot_keys) part = ((const device uint4*)(cache + ulong(blk) * BLOCK))[at];
      }
      ((threadgroup uint4*)keys)[u] = part;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto s_lat = score_lat.template get_destination_cooperative_tensor<Lat, decltype(k_lat), float>();
    auto s_rope =
        score_rope.template get_destination_cooperative_tensor<decltype(q_rope), decltype(k_rope), float>();
    score_lat.run(q_lat, k_lat, s_lat);
    score_rope.run(q_rope, k_rope, s_rope);
    // tiles are added in memory: the two products may lay their results out differently
    for (ushort i = 0; i < s_lat.get_capacity(); ++i) {
      if (!s_lat.is_valid_element(i)) continue;
      const auto at = s_lat.get_multidimensional_index(i);
      mix[uint(at[1]) * TILE + uint(at[0])] = s_lat[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort i = 0; i < s_rope.get_capacity(); ++i) {
      if (!s_rope.is_valid_element(i)) continue;
      const auto at = s_rope.get_multidimensional_index(i);
      mix[uint(at[1]) * TILE + uint(at[0])] += s_rope[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* mine = mix + head * TILE + col;
    const uint4 key = first * 4u + col + uint4(0u, 1u, 2u, 3u);
    const float4 raw = float4(mine[0], mine[1], mine[2], mine[3]) * a.mla_scale;
    const float4 s = select(float4(-INFINITY), raw, key < count);
    const float top_s = max(m, quad_max(max(max(s.x, s.y), max(s.z, s.w))));
    const float keep = m == -INFINITY ? 0.0f : precise::exp(m - top_s);
    const float4 p = select(float4(0.0f), precise::exp(s - top_s), key < count);
    l = fma(l, keep, quad_sum(p.x + p.y + p.z + p.w));
    m = top_s;
    mine[0] = p.x; mine[1] = p.y; mine[2] = p.z; mine[3] = p.w;
    if (col == 0u) decay[head] = keep;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort i = 0; i < low.get_capacity(); ++i)
      if (low.is_valid_element(i)) low[i] *= decay[uint(low.get_multidimensional_index(i)[1])];
    for (ushort i = 0; i < high.get_capacity(); ++i)
      if (high.is_valid_element(i)) high[i] *= decay[uint(high.get_multidimensional_index(i)[1])];
    blend.run(weights, v_low, low);
    blend.run(weights, v_high, high);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (col == 0u) decay[head] = l > 0.0f ? 1.0f / l : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device float* out = olat + ulong(row) * HEADS * LAT;
  for (ushort i = 0; i < low.get_capacity(); ++i) {
    if (!low.is_valid_element(i)) continue;
    const auto at = low.get_multidimensional_index(i);
    out[uint(at[1]) * LAT + uint(at[0])] = low[i] * decay[uint(at[1])];
  }
  for (ushort i = 0; i < high.get_capacity(); ++i) {
    if (!high.is_valid_element(i)) continue;
    const auto at = high.get_multidimensional_index(i);
    out[uint(at[1]) * LAT + 256u + uint(at[0])] = high[i] * decay[uint(at[1])];
  }
}
#endif
