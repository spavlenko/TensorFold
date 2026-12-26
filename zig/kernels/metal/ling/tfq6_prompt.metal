// TFQ6 products of prompt rounds (over 16 rows) on the tensor units: a block is decoded once for up to 64 rows.
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

struct LingTfq6RowsArgs {
  uint k;       // the matrix's columns, a multiple of 128
  uint n;       // its rows, a multiple of 128
  uint rows;    // dense: input rows; experts: unused
  uint rate_x2; // dense: the matrix's rate in half bits
  uint proj;    // experts: 0 gate, 1 up, 2 down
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

// A dense matrix times FP32 rotated rows: raw FP32 sums, finished by tfq6_split_out_a16. Grid (n / 128, rows / 64).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_tfq6_prompt_dense(
    const device uint* words [[buffer(0)]], const device half* scales [[buffer(1)]],
    const device float* X [[buffer(2)]], device float* Y [[buffer(3)]], constant LingTfq6RowsArgs& a [[buffer(4)]],
    uint3 gid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup int8_t block[128 * 128];
  const uint rb = gid.x, first = gid.y * 64u, n_bc = a.k >> 7;
  if (rb >= (a.n >> 7) || first >= a.rows) return;
  const device uint* W = words + ulong(rb) * n_bc * (256ul * a.rate_x2);
  const device half* sc = scales + ulong(rb) * n_bc;
  const device float* x = X + ulong(first) * a.k;
  device float* y = Y + ulong(first) * a.n + rb * 128u;
  const float unit = TFQ6_UNIT_TBL[a.rate_x2];
  const uint nb = min(64u, a.rows - first);
  if (nb > 48u) ling_tfq6_rows<64>(W, sc, unit, a.rate_x2, x, y, a.k, a.n, nb, sg, lane, block);
  else if (nb > 32u) ling_tfq6_rows<48>(W, sc, unit, a.rate_x2, x, y, a.k, a.n, nb, sg, lane, block);
  else ling_tfq6_rows<32>(W, sc, unit, a.rate_x2, x, y, a.k, a.n, nb, sg, lane, block);
}

// One projection of every routed expert for the rows that picked it. Grid (n / 128, slots).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_tfq6_prompt_experts(
    const device uint* words [[buffer(0)]], const device half* scales [[buffer(1)]],
    const device Tfq6ExpertDesc* descs [[buffer(2)]], const device uint* slots [[buffer(3)]],
    const device uint* nslots [[buffer(4)]], const device half* X [[buffer(5)]], const device half* X_up [[buffer(6)]],
    device float* Y [[buffer(7)]], constant LingTfq6RowsArgs& a [[buffer(8)]],
    uint3 gid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup int8_t block[128 * 128];
  const uint rb = gid.x, slot = gid.y, n_bc = a.k >> 7;
  if (rb >= (a.n >> 7) || slot >= nslots[0]) return;
  const Tfq6ExpertDesc d = descs[slots[3u * slot]];
  const uint r2 = a.proj == 0u ? d.g_r2 : (a.proj == 1u ? d.u_r2 : d.d_r2);
  const ulong w_off = a.proj == 0u ? d.g_w_off : (a.proj == 1u ? d.u_w_off : d.d_w_off);
  const uint sc_off = a.proj == 0u ? d.g_sc_off : (a.proj == 1u ? d.u_sc_off : d.d_sc_off);
  const device uint* W = words + w_off + ulong(rb) * n_bc * (256ul * r2);
  const device half* sc = scales + sc_off + ulong(rb) * n_bc;
  const device half* rows = (a.proj == 1u && (d.flags & 1u) == 0u) ? X_up : X;
  const float unit = TFQ6_UNIT_TBL[r2] * 4.0f; // the FP16 inputs are a quarter of the rotated rows
  const uint end = slots[3u * slot + 1u] + slots[3u * slot + 2u];
  for (uint at = slots[3u * slot + 1u]; at < end; at += 64u) {
    const uint nb = min(64u, end - at);
    const device half* x = rows + ulong(at) * a.k;
    device float* y = Y + ulong(at) * a.n + rb * 128u;
    if (nb > 32u) ling_tfq6_rows<64>(W, sc, unit, r2, x, y, a.k, a.n, nb, sg, lane, block);
    else if (nb > 16u) ling_tfq6_rows<32>(W, sc, unit, r2, x, y, a.k, a.n, nb, sg, lane, block);
    else ling_tfq6_rows<16>(W, sc, unit, r2, x, y, a.k, a.n, nb, sg, lane, block);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
#endif
