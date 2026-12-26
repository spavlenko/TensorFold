//! Ling's TFQ6 prompt kernels on this GPU: every sum of every tail length against the host's own arithmetic.
const std = @import("std");
const mtl = @import("metal");
const tfq6 = @import("tfq6_format");

const source = @import("ling_sources").tfq6_prompt;
const SplitArgs = extern struct { rows: u32, ldx: u32, cols: u32, k: u32, has_su: u32 };
const RowsArgs = extern struct { k: u32, n: u32, rows: u32, rate_x2: u32, proj: u32 = 0 };
const k = 384;
const n = 256;
const rate = 12;
const sentinel: u32 = 0x4b3c614e;

fn bytes(T: type, b: mtl.Buffer, len: usize) []T {
    return @alignCast(std.mem.bytesAsSlice(T, b.contents()[0 .. len * @sizeOf(T)]));
}

/// Row `r` of the input: ordinary values, or one of the shapes a scale shared by 128 columns could get wrong.
fn value(rng: std.Random, r: usize, c: usize) f32 {
    const v = rng.float(f32) * 2 - 1;
    return switch (r % 9) {
        1 => if (c % 128 == 5) v * 3e4 else v,
        2 => if (c / 128 == 1) 0 else v,
        3 => 0,
        4 => 1,
        5 => if (c == 200) std.math.nan(f32) else v,
        6 => if (c == 300) std.math.inf(f32) else v,
        7 => v * 1e-20,
        8 => if (c % 128 == 77) 1 else 0,
        else => v,
    };
}

fn check(digits: u32, rows: u32) !void {
    const a = std.testing.allocator;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = try mtl.Device.init();
    defer device.deinit();
    const lib = try mtl.Library.fromSource(device, source, mtl.CompileOptions.mlx());
    defer lib.deinit();
    var name: [32]u8 = undefined;
    const split = try mtl.Pipeline.initOptional(device, lib, try std.fmt.bufPrint(&name, "tf_ling_tfq6_prompt_split{d}", .{digits}), false);
    defer split.deinit();
    const dense = try mtl.Pipeline.initOptional(device, lib, try std.fmt.bufPrint(&name, "tf_ling_tfq6_prompt_dense{d}", .{digits}), false);
    defer dense.deinit();
    const queue = try device.queue();
    defer queue.deinit();

    const blocks = n / 128 * (k / 128);
    const words_n = blocks * tfq6.rate_specs[rate].block128Words();
    const plane: usize = rows * k;
    const guard = 128; // sentinels after the outputs
    var b: [7]mtl.Buffer = undefined;
    for (&b, [_]usize{ plane * 2, k * 2, words_n * 4, blocks * 2, plane * digits, rows * (k / 128) * 4, (rows * n + guard) * 4 }) |*x, len| x.* = try device.buffer(len, mtl.ResourceOptions.shared);
    defer for (b) |x| x.deinit();
    const x, const su, const words, const scales, const digit, const units, const out = b;

    var prng = std.Random.DefaultPrng.init(rows * 16 + digits);
    const rng = prng.random();
    rng.bytes(words.contents()[0 .. words_n * 4]);
    const s = bytes(f16, scales, blocks);
    for (s) |*v| v.* = @floatCast(0.001 + 0.05 * rng.float(f32));
    const sign = bytes(f16, su, k);
    for (sign) |*v| v.* = if (rng.boolean()) 1 else -1;
    for (bytes(u16, x, plane), 0..) |*v, i| v.* = @truncate(@as(u32, @bitCast(value(rng, i / k, i % k))) >> 16);
    @memset(bytes(u32, out, rows * n + guard), sentinel);

    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    e.setPipeline(split);
    for ([_]mtl.Buffer{ x, su, digit, units }, 0..) |buf, i| e.setBuffer(buf, 0, @intCast(i));
    e.setValue(SplitArgs{ .rows = rows, .ldx = k, .cols = k, .k = k, .has_su = 1 }, 4);
    e.dispatchGroups(mtl.Size.of(k / 128, rows, 1), mtl.Size.of(32, 1, 1));
    e.setPipeline(dense);
    for ([_]mtl.Buffer{ words, scales, digit, units, out }, 0..) |buf, i| e.setBuffer(buf, 0, @intCast(i));
    e.setValue(RowsArgs{ .k = k, .n = n, .rows = rows, .rate_x2 = rate }, 5);
    e.dispatchGroups(mtl.Size.of(n / 128, (rows + 63) / 64, 1), mtl.Size.of(256, 1, 1));
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailed;

    // the host's weights: blocks of 8x8 tiles, a column of tiles after another
    const w = try a.alloc(i8, n * k);
    defer a.free(w);
    const tile_words = tfq6.rate_specs[rate].w_tot;
    for (0..blocks * 64) |t| {
        var tile: [256]i8 = undefined;
        try tfq6.decodeTileI8(bytes(u32, words, words_n)[t * tile_words ..][0..tile_words], rate, &tile, null);
        const row = t / 64 / (k / 128) * 128 + t % 8 * 16;
        const col = t / 64 % (k / 128) * 128 + t % 64 / 8 * 16;
        for (tile, 0..) |v, i| w[(row + i / 16) * k + col + i % 16] = v;
    }

    const d = bytes(i8, digit, plane * digits);
    const u = bytes(f32, units, rows * (k / 128));
    const y = bytes(f32, out, rows * n + guard);
    for (0..rows) |r| {
        for (0..k / 128) |bc| {
            // the digits give the rotated values within half a step, plus the FP32 rotation's own rounding
            var v: [128]f64 = undefined;
            for (&v, 0..) |*q, c| q.* = @as(f32, @bitCast(@as(u32, bytes(u16, x, plane)[r * k + bc * 128 + c]) << 16)) * sign[bc * 128 + c];
            var h: usize = 1;
            while (h < 128) : (h *= 2) for (0..128) |c| if (c & h == 0) {
                const p, const q = .{ v[c], v[c + h] };
                v[c] = p + q;
                v[c + h] = p - q;
            };
            var most: f64 = 0;
            var bad = false;
            for (&v) |*q| {
                q.* /= @sqrt(128.0);
                most = @max(most, @abs(q.*));
                bad = bad or !std.math.isFinite(q.*);
            }
            const unit = u[r * (k / 128) + bc];
            try std.testing.expectEqual(bad, std.math.isNan(unit));
            if (bad) continue;
            for (v, 0..) |q, c| {
                var whole: i64 = 0;
                for (0..digits) |p| whole += @as(i64, d[p * plane + r * k + bc * 128 + c]) << @intCast(8 * p);
                try std.testing.expect(@abs(@as(f64, @floatFromInt(whole)) * unit - q) <= 0.5 * @as(f64, unit) + most * 1e-6);
            }
        }
        for (0..n) |i| {
            var sum: f32 = 0;
            for (0..k / 128) |bc| {
                var part = [2]i32{ 0, 0 };
                for (bc * 128..bc * 128 + 128) |c| for (0..digits) |p| {
                    const v = @as(i32, d[p * plane + r * k + c]) * w[i * k + c];
                    if (p == 2) part[1] += v else part[0] += v << @intCast(8 * p);
                };
                const block = @mulAdd(f32, @floatFromInt(part[1]), 65536, @floatFromInt(part[0]));
                const scale = @as(f32, s[i / 128 * (k / 128) + bc]) * tfq6.rate_specs[rate].unitF32();
                sum = @mulAdd(f32, block, scale * u[r * (k / 128) + bc], sum);
            }
            const got = y[r * n + i];
            if (std.math.isNan(sum)) try std.testing.expect(std.math.isNan(got)) else try std.testing.expectEqual(sum, got);
        }
    }
    for (bytes(u32, out, rows * n + guard)[rows * n ..]) |v| try std.testing.expectEqual(sentinel, v);
}

test "ling tfq6 prompt: digits and sums of every tail length are the host's" {
    for ([_]u32{ 2, 3 }) |digits| for ([_]u32{ 17, 24, 25, 32, 33, 48, 49, 64, 65, 96, 97, 112, 113, 127, 128, 129, 145 }) |rows| {
        errdefer std.debug.print("digits {d}, rows {d}\n", .{ digits, rows });
        try check(digits, rows);
    };
}
