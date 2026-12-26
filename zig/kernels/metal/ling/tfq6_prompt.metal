// TFQ6 products of prompt rounds (over 16 rows) on the tensor units: a block is decoded once for up to 64 rows.
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

struct LingTfq6RowsArgs {
  uint k;       // the matrix's columns, a multiple of 128
  uint n;       // its rows, a multiple of 128
  uint rows;    // dense: input rows; experts: rows of X and Y
  uint rate_x2; // dense: the matrix's rate in half bits
  uint proj;    // experts: 0 gate, 1 up, 2 down
  uint experts; // experts: entries of descs
  uint slots;   // experts: the grid's slots
};

// One 128x128 block as signed bytes: eight simdgroups decode a row of 16x16 tiles each.
template <uint R2>
inline void ling_tfq6_block_t(const device uint* blk, ushort sg, ushort lane, threadgroup int8_t* out) {
  constexpr uint TW = 4u * R2;
  const Tfq6LaneConst lc = tfq6_make_lane_const<R2>(lane);
  threadgroup int8_t* row = out + (sg * 16u + (uint(lane) >> 1)) * 128u + (uint(lane) & 1u) * 8u;
  TF_UNROLL2 for (uint tc = 0u; tc < 8u; ++tc) {
    *reinterpret_cast<threadgroup uint2*>(row + tc * 16u) = tfq6_decode_adj_u2_t<R2>(blk + (tc * 8u + sg) * TW, lc);
  }
}

inline void ling_tfq6_block(uint r2, const device uint* blk, ushort sg, ushort lane, threadgroup int8_t* out) {
#define LING_TFQ6_RATE(R) case R: ling_tfq6_block_t<R>(blk, sg, lane, out); return;
  switch (r2) {
    LING_TFQ6_RATE(3u) LING_TFQ6_RATE(4u) LING_TFQ6_RATE(5u) LING_TFQ6_RATE(6u) LING_TFQ6_RATE(7u)
    LING_TFQ6_RATE(8u) LING_TFQ6_RATE(9u) LING_TFQ6_RATE(10u) LING_TFQ6_RATE(11u) LING_TFQ6_RATE(12u)
  }
#undef LING_TFQ6_RATE
}

struct LingTfq6SplitArgs {
  uint rows;
  uint ldx;    // BF16 values between input rows
  uint cols;   // columns the input holds; the rest up to `k` are zero
  uint k;      // padded columns, a multiple of 128
  uint has_su;
};

// Rotates BF16 rows to two planes D of int8 digits, low then high, and S, a power of two for each 128 columns.
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ling_tfq6_prompt_split(
    const device bfloat* X [[buffer(0)]], const device half* su [[buffer(1)]], device int8_t* D [[buffer(2)]],
    device float* S [[buffer(3)]], constant LingTfq6SplitArgs& a [[buffer(4)]],
    uint2 gid [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint c0 = gid.x * 128u;
  if (c0 >= a.k || gid.y >= a.rows) return;
  const device bfloat* x = X + ulong(gid.y) * a.ldx + c0 + lane;
  float4 v = 0.0f;
  TF_UNROLL for (uint j = 0u; j < 4u; ++j) if (c0 + lane + 32u * j < a.cols) v[j] = float(x[32u * j]);
  if (a.has_su != 0u) {
    const device half* s = su + c0 + lane;
    v *= float4(float(s[0]), float(s[32]), float(s[64]), float(s[96]));
  }
  tfq6_fwht128_simd4(v, lane, TFQ6_FWHT_SCALE);
  constexpr float MOST = 32639.0f; // 127 * 256 + 127, both digits at their most
  const uint4 size = as_type<uint4>(v) & 0x7fffffffu; // as integers NaN and infinity are above every number
  const float most = as_type<float>(simd_max(max(max(size.x, size.y), max(size.z, size.w))));
  float up = 0.0f, unit = 1.0f; // a block of zeros, or of less than 2^-90, is zero
  if (as_type<uint>(most) >= as_type<uint>(0x1p90f)) unit = NAN;
  else if (most >= 0x1p-90f) {
    const uint e = as_type<uint>(most) >> 23; // most * 2^(127 + 14 - e) is in [2^14, 2^15)
    up = as_type<float>((254u + 14u - e) << 23);
    unit = as_type<float>((e - 14u) << 23);
    if (most * up > MOST) { up *= 0.5f; unit *= 2.0f; }
  }
  const int4 n = up == 0.0f ? int4(0) : int4(rint(v * up));
  const int4 low = (n << 24) >> 24, high = (n - low) >> 8;
  device int8_t* d = D + ulong(gid.y) * a.k + c0 + lane;
  d[0] = int8_t(low.x); d[32] = int8_t(low.y); d[64] = int8_t(low.z); d[96] = int8_t(low.w);
  d += ulong(a.rows) * a.k;
  d[0] = int8_t(high.x); d[32] = int8_t(high.y); d[64] = int8_t(high.z); d[96] = int8_t(high.w);
  if (lane == 0u) S[ulong(gid.y) * (a.k >> 7) + gid.x] = unit;
}

// 128 outputs of `nb` <= BM split rows, in FP32 in block order; the sum over a block is an exact integer.
template <int BM>
inline void ling_tfq6_split_rows(const device uint* W, const device half* sc, float unit, uint r2,
                                 const device int8_t* D, ulong plane, const device float* S, device float* Y, uint k,
                                 uint n, uint nb, ushort sg, ushort lane, threadgroup int8_t* block) {
  using namespace mpp::tensor_ops;
  using Rows = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
  using Block = tensor<threadgroup int8_t, extents<int32_t, 128, 128>, tensor_inline>;
  constexpr auto first = matmul2d_descriptor(BM, 128, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto more =
      matmul2d_descriptor(BM, 128, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<first, execution_simdgroups<8>> mul;
  matmul2d<more, execution_simdgroups<8>> add;
  Block right(block, extents<int32_t, 128, 128>());
  auto plane_of = [&](uint p) {
    return Rows(const_cast<device int8_t*>(D + ulong(p) * plane), dextents<int32_t, 2>(int(k), int(nb)));
  };
  auto low = plane_of(0u), high = plane_of(1u);
  using Part = decltype(low.template slice<128, BM>(0, 0));
  using Sum = decltype(mul.template get_destination_cooperative_tensor<Part, Block, int32_t>());
  auto at_of = mul.template get_destination_cooperative_tensor<Part, Block, int32_t>();
  constexpr ushort ROOM = 64; // 48 rows share out unevenly: a thread holds 16 to 32 of their sums
  const ushort held = min(ushort(at_of.get_capacity()), ROOM);
  float acc[ROOM];
  TF_UNROLL for (ushort i = 0; i < held; ++i) acc[i] = 0.0f;
  const uint n_bc = k >> 7;
  for (uint bc = 0u; bc < n_bc; ++bc) {
    ling_tfq6_block(r2, W + ulong(bc) * (256ul * r2), sg, lane, block);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // a digit's sum is at most 2^21 and two digits' at most 2^29
    auto run = [&](auto op, const thread Rows& rows, thread Sum& out) {
      if (nb == uint(BM)) {
        auto left = rows.template slice<128, BM>(int(bc * 128u), 0);
        op.run(left, right, out);
      } else {
        auto left = rows.slice(int(bc * 128u), 0);
        op.run(left, right, out);
      }
    };
    auto sum = mul.template get_destination_cooperative_tensor<Part, Block, int32_t>();
    run(mul, high, sum);
    TF_UNROLL for (ushort i = 0; i < held; ++i) sum[i] <<= 8;
    run(add, low, sum);
    const float scale = float(sc[bc]) * unit;
    TF_UNROLL for (ushort i = 0; i < held; ++i) {
      if (!sum.is_valid_element(i)) continue;
      const uint row = min(uint(sum.get_multidimensional_index(i)[1]), nb - 1u);
      acc[i] = fma(float(sum[i]), scale * S[row * n_bc + bc], acc[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const bool known = at_of.get_capacity() <= ROOM; // more would lose sums: say so
  TF_UNROLL for (ushort i = 0; i < held; ++i) {
    if (!at_of.is_valid_element(i)) continue;
    const auto at = at_of.get_multidimensional_index(i);
    if (uint(at[1]) < nb) Y[ulong(at[1]) * n + uint(at[0])] = known ? acc[i] : NAN;
  }
}

// A dense matrix times split rows: raw FP32 sums, finished by tfq6_split_out_a16. Grid (n / 128, rows / 64).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_tfq6_prompt_dense(
    const device uint* words [[buffer(0)]], const device half* scales [[buffer(1)]],
    const device int8_t* D [[buffer(2)]], const device float* S [[buffer(3)]], device float* Y [[buffer(4)]],
    constant LingTfq6RowsArgs& a [[buffer(5)]], uint3 gid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup int8_t block[128 * 128];
  const uint rb = gid.x, first = gid.y * 64u, n_bc = a.k >> 7;
  if (rb >= (a.n >> 7) || first >= a.rows) return;
  const device uint* W = words + ulong(rb) * n_bc * (256ul * a.rate_x2);
  const device half* sc = scales + ulong(rb) * n_bc;
  const device int8_t* d = D + ulong(first) * a.k;
  const device float* s = S + ulong(first) * n_bc;
  device float* y = Y + ulong(first) * a.n + rb * 128u;
  const float unit = TFQ6_UNIT_TBL[a.rate_x2];
  const ulong plane = ulong(a.rows) * a.k;
  const uint nb = min(64u, a.rows - first);
#define LING_TFQ6_ROWS(BM) \
  ling_tfq6_split_rows<BM>(W, sc, unit, a.rate_x2, d, plane, s, y, a.k, a.n, nb, sg, lane, block)
  if (nb > 48u) LING_TFQ6_ROWS(64);
  else if (nb > 32u) LING_TFQ6_ROWS(48);
  else LING_TFQ6_ROWS(32);
#undef LING_TFQ6_ROWS
}

// 128 outputs of `nb` <= BM rows: FP32 sums of a block's exact FP32 products, scaled and added in block order.
template <int BM, typename T>
inline void ling_tfq6_rows(const device uint* W, const device half* sc, float unit, uint r2, const device T* X,
                           device float* Y, uint k, uint n, uint nb, ushort sg, ushort lane,
                           threadgroup int8_t* block) {
  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(BM, 128, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<shape, execution_simdgroups<8>> op;
  tensor<threadgroup int8_t, extents<int32_t, 128, 128>, tensor_inline> right(block, extents<int32_t, 128, 128>());
  tensor<device T, dextents<int32_t, 2>, tensor_inline> rows(const_cast<device T*>(X),
                                                                 dextents<int32_t, 2>(int(k), int(nb)));
  auto part = rows.template slice<128, BM>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<decltype(part), decltype(right), float>();
  TF_UNROLL for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
  for (uint bc = 0u; bc < (k >> 7); ++bc) {
    ling_tfq6_block(r2, W + ulong(bc) * (256ul * r2), sg, lane, block);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto sum = op.template get_destination_cooperative_tensor<decltype(part), decltype(right), float>();
    if (nb == uint(BM)) {
      auto left = rows.template slice<128, BM>(int(bc * 128u), 0);
      op.run(left, right, sum);
    } else {
      auto left = rows.slice(int(bc * 128u), 0);
      op.run(left, right, sum);
    }
    const float scale = float(sc[bc]) * unit;
    TF_UNROLL for (ushort i = 0; i < sum.get_capacity(); ++i) acc[i] = fma(sum[i], scale, acc[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  TF_UNROLL for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    const auto at = acc.get_multidimensional_index(i);
    if (uint(at[1]) < nb) Y[ulong(at[1]) * n + uint(at[0])] = acc[i];
  }
}

// Written for the number of cuts when a plan does not fit its buffers: every row of the products is then NaN.
constant uint LING_TFQ6_REFUSED = 0xffffffffu;

// One projection of routed experts for up to 64 of the rows that picked each. Grid (n / 128, slots).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_tfq6_prompt_experts(
    const device uint* words [[buffer(0)]], const device half* scales [[buffer(1)]],
    const device Tfq6ExpertDesc* descs [[buffer(2)]], const device packed_uint3* cuts [[buffer(3)]],
    const device uint* ncuts [[buffer(4)]], const device half* X [[buffer(5)]], const device half* X_up [[buffer(6)]],
    device float* Y [[buffer(7)]], constant LingTfq6RowsArgs& a [[buffer(8)]],
    uint3 gid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup int8_t block[128 * 128];
  const uint rb = gid.x, slot = gid.y, n_bc = a.k >> 7, tid = sg * 32u + lane, found = ncuts[0];
  if (rb >= (a.n >> 7) || slot >= a.slots) return;
  if (found > a.slots) {
    // the groups share out all rows between them
    if (tid < 128u) for (uint r = slot; r < a.rows; r += a.slots) Y[ulong(r) * a.n + rb * 128u + tid] = NAN;
    return;
  }
  if (slot >= found) return;
  const uint expert = cuts[slot].x, at = cuts[slot].y, nb = cuts[slot].z;
  if (nb == 0u || at >= a.rows) return;
  const bool known = expert < a.experts;
  const Tfq6ExpertDesc d = descs[known ? expert : 0u];
  const uint r2 = a.proj == 0u ? d.g_r2 : (a.proj == 1u ? d.u_r2 : d.d_r2);
  device float* y = Y + ulong(at) * a.n + rb * 128u;
  if (!known || nb > 64u || nb > a.rows - at || r2 < 3u || r2 > 12u) {
    if (tid < 128u) for (uint r = 0u; r < min(nb, a.rows - at); ++r) y[ulong(r) * a.n + tid] = NAN;
    return;
  }
  const ulong w_off = a.proj == 0u ? d.g_w_off : (a.proj == 1u ? d.u_w_off : d.d_w_off);
  const uint sc_off = a.proj == 0u ? d.g_sc_off : (a.proj == 1u ? d.u_sc_off : d.d_sc_off);
  const device uint* W = words + w_off + ulong(rb) * n_bc * (256ul * r2);
  const device half* sc = scales + sc_off + ulong(rb) * n_bc;
  const device half* x = ((a.proj == 1u && (d.flags & 1u) == 0u) ? X_up : X) + ulong(at) * a.k;
  const float unit = TFQ6_UNIT_TBL[r2] * 4.0f; // the FP16 inputs are a quarter of the rotated rows
#define LING_TFQ6_ROWS(BM) ling_tfq6_rows<BM>(W, sc, unit, r2, x, y, a.k, a.n, nb, sg, lane, block)
  if (nb > 48u) LING_TFQ6_ROWS(64);
  else if (nb > 32u) LING_TFQ6_ROWS(48);
  else if (nb > 16u) LING_TFQ6_ROWS(32);
  else LING_TFQ6_ROWS(16);
#undef LING_TFQ6_ROWS
}

struct LingTfq6CutArgs {
  uint slots; // the most slots a plan has
  uint rows;  // the rows they hold together
  uint room;  // entries of cuts
};

// Cuts the plan's slots into slots of at most 64 rows, so a busy expert's rows run side by side. One thread.
[[kernel, max_total_threads_per_threadgroup(1)]] void tf_ling_tfq6_prompt_cut(
    const device packed_uint3* slots [[buffer(0)]], const device uint* nslots [[buffer(1)]],
    device packed_uint3* cuts [[buffer(2)]], device uint* ncuts [[buffer(3)]],
    constant LingTfq6CutArgs& a [[buffer(4)]]) {
  uint n = 0u, row = 0u;
  bool fits = nslots[0] <= a.slots;
  for (uint i = 0u; fits && i < nslots[0]; ++i) {
    const uint3 s = slots[i];
    // slots follow each other without a gap, so the rows left bound this loop and the next
    fits = s.y == row && s.z <= a.rows - row && (s.z + 63u) / 64u <= a.room - n;
    if (!fits) break;
    for (uint at = 0u; at < s.z; at += 64u) cuts[n++] = uint3(s.x, row + at, min(64u, s.z - at));
    row += s.z;
  }
  ncuts[0] = fits && row == a.rows ? n : LING_TFQ6_REFUSED;
}
#endif
