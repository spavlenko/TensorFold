//! TFQ6 pipelines and dispatch for Ling: dense matrices (rotate, then decode) and the routed experts.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("ling_sources");
const nk = @import("native_kernels.zig");
const native = @import("native_tfq6.zig");

const Ref = nk.Ref;
const bind = nk.bind;

/// Tfq6Params in tfq6/tfq6.metal.
const DenseArgs = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    orig_n: u32,
    orig_k: u32,
    ldx: u32,
    ldo: u32,
    rate_x2: u32,
    has_su: u32,
    has_sv: u32,
    is_mixed: u32 = 0,
    add_res: u32 = 0,
    n_experts: u32 = 1,
    row_off: u32 = 0,
    k_off: u32 = 0,
    pad0: u32 = 0,
};

/// Tfq6MoeArgs in deepseek_v41/tfq6_common.metal.
const MoeArgs = extern struct { hidden: u32, inter: u32, topk: u32, pairs: u32, ks_gu: u32 = 1, ks_dn: u32 = 1, limit: f32, pad0: u32 = 0 };
const PlanArgs = extern struct { pairs: u32, experts: u32 };
/// LingTfq6RowsArgs in ling/tfq6_prompt.metal.
const RowsArgs = extern struct { k: u32, n: u32, rows: u32, rate_x2: u32 = 0, proj: u32 = 0, experts: u32 = 0, slots: u32 = 0 };
/// LingTfq6CutArgs in ling/tfq6_prompt.metal.
const CutArgs = extern struct { slots: u32, rows: u32, room: u32 };
/// LingTfq6SplitArgs in ling/tfq6_prompt.metal.
const SplitArgs = extern struct { rows: u32, ldx: u32, cols: u32, k: u32, has_su: u32 };
const SumArgs = extern struct { hidden: u32, topk: u32, has_shared: u32 };

/// Gate/up and down come in four forms: one row, exactly two, two or three, and any number of rows an expert.
const Counts = enum { one, two, three, many };

/// Prompt rounds on the tensor units: a block of a matrix is decoded once for up to `rows` rows.
pub const Prompt = struct {
    const rows = 64;
    /// The smallest rounds the kernels win, measured on an M5 Ultra; both stay above 16 rows, whose bits drafts need.
    pub const dense_from = 17;
    const routed_from = 25;
    /// Int8 digits of a dense matrix's rotated input; with their scales they fit the FP32 rows' room.
    const digits = 2;
    split: mtl.Pipeline,
    dense: mtl.Pipeline,
    cut: mtl.Pipeline,
    experts: mtl.Pipeline,

    fn load(device: mtl.Device) ?Prompt {
        const lib = mtl.Library.fromSourceNoLog(device, sources.tfq6_prompt, mtl.CompileOptions.mlx()) catch return null;
        defer lib.deinit();
        var p: Prompt = undefined;
        const names = .{ "tf_ling_tfq6_prompt_split", "tf_ling_tfq6_prompt_dense", "tf_ling_tfq6_prompt_cut", "tf_ling_tfq6_prompt_experts" };
        inline for (names, .{ "split", "dense", "cut", "experts" }, 0..) |name, field, i| {
            @field(p, field) = mtl.Pipeline.initOptional(device, lib, name, false) catch {
                inline for (.{ "split", "dense", "cut", "experts" }, 0..) |made, j| if (j < i) @field(p, made).deinit();
                return null;
            };
        }
        return p;
    }
};

/// Rates the container allows, in half bits; a fixed-rate decoder is looked up for each.
const rates = 13;

pub const Pipes = struct {
    rotate: mtl.Pipeline,
    /// [0] decodes any rate; [n] is the library's fixed-rate form for rate_x2 == n, where it has one.
    decode_one: [rates]?mtl.Pipeline,
    decode_rows: [rates]?mtl.Pipeline,
    /// The same choice for small steps: a tile's blocks split between simdgroups, finished by `split_out`.
    decode_split: [rates]?mtl.Pipeline,
    split_out: mtl.Pipeline,
    plan: mtl.Pipeline,
    prep: mtl.Pipeline,
    gate_up: [4]mtl.Pipeline,
    swiglu: mtl.Pipeline,
    down: [4]mtl.Pipeline,
    down_out: mtl.Pipeline,
    sum: mtl.Pipeline,
    prompt: ?Prompt,

    /// `tensor_units`: prompt rounds may use them, where the GPU and the system have them.
    pub fn load(device: mtl.Device, tensor_units: bool) !Pipes {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        var p: Pipes = undefined;
        const dense = try mtl.Library.fromSource(device, sources.tfq6_dense, mtl.CompileOptions.mlx());
        defer dense.deinit();
        p.rotate = try mtl.Pipeline.init(device, dense, "tfq6_fwht128_x_a16_bf16", false);
        p.split_out = try mtl.Pipeline.init(device, dense, "tfq6_split_out_a16_bf16", false);
        inline for (.{ "decode_one", "decode_rows", "decode_split" }, .{ "tfq6_decode_m1_a16_bf16", "tfq6_decode_mtp_a16_bf16", "tfq6_decode_split_a16" }) |field, name| {
            const set = &@field(p, field);
            set.* = @splat(null);
            set[0] = try mtl.Pipeline.init(device, dense, name, false);
            for (1..rates) |r| {
                // most rates have no fixed form: the lookup keeps its message instead of logging an error
                var buf: [48]u8 = undefined;
                var said: [256]u8 = undefined;
                var said_len: usize = 0;
                set[r] = mtl.Pipeline.initWithLog(device, dense, try std.fmt.bufPrint(&buf, name ++ "_r{d}", .{r}), false, &said, &said_len) catch null;
            }
        }
        const moe = try mtl.Library.fromSource(device, sources.tfq6_moe, mtl.CompileOptions.mlx());
        defer moe.deinit();
        p.plan = try mtl.Pipeline.init(device, moe, "tf_ling_tfq6_plan", false);
        p.prep = try mtl.Pipeline.init(device, moe, "tfq6_dsv41_prep_x", false);
        p.swiglu = try mtl.Pipeline.init(device, moe, "tf_ling_tfq6_swiglu", false);
        p.down_out = try mtl.Pipeline.init(device, moe, "tfq6_dsv41_down_reduce_out", false);
        p.sum = try mtl.Pipeline.init(device, moe, "tf_ling_tfq6_sum", false);
        const suffixes = [4][]const u8{ "m1", "m2", "m23", "mu" };
        for (suffixes, 0..) |form, i| {
            var buf: [48]u8 = undefined;
            p.gate_up[i] = try mtl.Pipeline.init(device, moe, try std.fmt.bufPrint(&buf, "tfq6_dsv41_gu_8sg_ks8_{s}", .{form}), false);
            p.down[i] = try mtl.Pipeline.init(device, moe, try std.fmt.bufPrint(&buf, "tfq6_dsv41_down_tr8_ks6_{s}", .{form}), false);
        }
        p.prompt = if (tensor_units) Prompt.load(device) else null;
        return p;
    }

    pub fn deinit(p: *Pipes) void {
        if (p.prompt) |x| {
            x.split.deinit();
            x.dense.deinit();
            x.cut.deinit();
            x.experts.deinit();
        }
        for (&p.gate_up) |*x| x.deinit();
        for (&p.down) |*x| x.deinit();
        for (p.decode_one, p.decode_rows, p.decode_split) |one, many, split_form| {
            if (one) |x| x.deinit();
            if (many) |x| x.deinit();
            if (split_form) |x| x.deinit();
        }
        inline for (.{ "rotate", "split_out", "plan", "prep", "swiglu", "down_out", "sum" }) |f| @field(p, f).deinit();
    }

    fn args(m: *const native.Matrix, rows: u32, ldx: u32, ldo: u32) DenseArgs {
        const at = m.at;
        return .{
            .rows = rows,
            .n = at.r,
            .k = at.c,
            .orig_n = at.orig_r,
            .orig_k = at.orig_c,
            .ldx = ldx,
            .ldo = ldo,
            .rate_x2 = at.rate_x2,
            .has_su = @intFromBool(at.su != null),
            .has_sv = @intFromBool(at.sv != null),
        };
    }

    /// The decoder for `rate_x2`: the fixed-rate form when the library has one, else the any-rate one.
    pub fn decoder(set: *const [rates]?mtl.Pipeline, rate_x2: u32) mtl.Pipeline {
        return (if (rate_x2 < rates) set[rate_x2] else null) orelse set[0].?;
    }

    /// `m`'s input rotation: BF16 rows `x` to FP32 rows of its padded columns in `rot`.
    pub fn rotateInput(p: *const Pipes, e: mtl.ComputeEncoder, m: *const native.Matrix, x: Ref, rot: Ref, rows: u32, ldx: u32) void {
        e.setPipeline(p.rotate);
        bind(e, .{ x, Ref{ .buf = m.buf, .off = m.at.su orelse 0 }, rot });
        e.setValue(args(m, rows, ldx, 0), 3);
        e.dispatchGroups(mtl.Size.of(m.at.c / 128, rows, 1), mtl.Size.of(32, 1, 1));
    }

    /// The product of `m` and the rotated rows, written `ldo` BF16 values apart.
    pub fn decode(p: *const Pipes, e: mtl.ComputeEncoder, m: *const native.Matrix, rot: Ref, out: Ref, rows: u32, ldo: u32) void {
        e.setPipeline(decoder(if (rows == 1) &p.decode_one else &p.decode_rows, m.at.rate_x2));
        const at = struct {
            fn f(b: mtl.Buffer, off: usize) Ref {
                return .{ .buf = b, .off = off };
            }
        }.f;
        // the per-row-block tables are read only for mixed rates, which the loader refuses
        bind(e, .{ at(m.buf, m.at.words), at(m.buf, m.at.scales), rot, out, at(m.buf, m.at.sv orelse 0), at(m.buf, 0), at(m.buf, 0) });
        e.setValue(args(m, rows, m.at.c, ldo), 7);
        // several rows: four simdgroups take two 16-row tiles each, so a loaded input serves both
        e.dispatchGroups(mtl.Size.of(m.at.r / 128, (rows + 7) / 8, 1), mtl.Size.of(if (rows > 1) 128 else 256, 1, 1));
    }

    /// `decode` for a small step: more threads a tile, the same sums, left as FP32 rows in `sums` for `splitOut`.
    pub fn split(p: *const Pipes, e: mtl.ComputeEncoder, m: *const native.Matrix, rot: Ref, sums: Ref, rows: u32) void {
        e.setPipeline(decoder(&p.decode_split, m.at.rate_x2));
        const most = @min(8, 32768 / m.at.c); // rows whose block sums fit the threadgroup memory
        const launches = (rows + most - 1) / most;
        const each = (rows + launches - 1) / launches;
        var r: u32 = 0;
        while (r < rows) : (r += each) {
            const n = @min(each, rows - r);
            bind(e, .{ Ref{ .buf = m.buf, .off = m.at.words }, Ref{ .buf = m.buf, .off = m.at.scales }, rot.at(@as(usize, r) * m.at.c * 4), sums.at(@as(usize, r) * m.at.r * 4) });
            e.setValue(args(m, n, m.at.c, m.at.r), 7);
            e.setThreadgroupMemory(@as(usize, n) * m.at.c, 0);
            e.dispatchGroups(mtl.Size.of(m.at.r / 16, 1, 1), mtl.Size.of(256, 1, 1));
        }
    }

    /// Where the digits' scales lie in the room of a prompt round's rotated input.
    fn unitsAt(m: *const native.Matrix, rot: Ref, rows: u32) Ref {
        return rot.at(@as(usize, rows) * m.at.c * Prompt.digits);
    }

    /// `rotateInput` for a prompt round: the rotated rows as int8 digits; the caller has checked `prompt`.
    pub fn promptInput(p: *const Pipes, e: mtl.ComputeEncoder, m: *const native.Matrix, x: Ref, rot: Ref, rows: u32, ldx: u32) void {
        e.setPipeline(p.prompt.?.split);
        bind(e, .{ x, Ref{ .buf = m.buf, .off = m.at.su orelse 0 }, rot, unitsAt(m, rot, rows) });
        e.setValue(SplitArgs{ .rows = rows, .ldx = ldx, .cols = m.at.orig_c, .k = m.at.c, .has_su = @intFromBool(m.at.su != null) }, 4);
        e.dispatchGroups(mtl.Size.of(m.at.c / 128, rows, 1), mtl.Size.of(32, 1, 1));
    }

    /// `split` for a prompt round, on the tensor units, from `promptInput`'s digits.
    pub fn promptRows(p: *const Pipes, e: mtl.ComputeEncoder, m: *const native.Matrix, rot: Ref, sums: Ref, rows: u32) void {
        e.setPipeline(p.prompt.?.dense);
        bind(e, .{ Ref{ .buf = m.buf, .off = m.at.words }, Ref{ .buf = m.buf, .off = m.at.scales }, rot, unitsAt(m, rot, rows), sums });
        e.setValue(RowsArgs{ .k = m.at.c, .n = m.at.r, .rows = rows, .rate_x2 = m.at.rate_x2 }, 5);
        e.dispatchGroups(mtl.Size.of(m.at.r / 128, (rows + Prompt.rows - 1) / Prompt.rows, 1), mtl.Size.of(256, 1, 1));
    }

    /// The second half of `split` or `promptRows`, after a barrier: BF16 rows from the sums.
    pub fn splitOut(p: *const Pipes, e: mtl.ComputeEncoder, m: *const native.Matrix, sums: Ref, out: Ref, rows: u32, ldo: u32) void {
        e.setPipeline(p.split_out);
        bind(e, .{ sums, out, Ref{ .buf = m.buf, .off = m.at.sv orelse 0 } });
        e.setValue(args(m, rows, m.at.c, ldo), 3);
        e.dispatchGroups(mtl.Size.of(m.at.r / 128, rows, 1), mtl.Size.of(32, 1, 1));
    }
};

/// The routed experts' working memory inside one buffer.
pub const Scratch = struct {
    slots: Ref,
    nslots: Ref,
    pairs: Ref,
    where: Ref,
    x_gate: Ref,
    x_up: Ref,
    gate_up: Ref,
    act: Ref,
    down: Ref,
    out: Ref,

    pub fn bytes(rows: usize, topk: usize, hidden: usize, inter: usize) usize {
        return native.ExpertScratch.of(rows, topk, hidden, inter).bytes;
    }

    pub fn of(buf: mtl.Buffer, rows: usize, topk: usize, hidden: usize, inter: usize) Scratch {
        var s: Scratch = undefined;
        inline for (comptime std.meta.fieldNames(Scratch), native.ExpertScratch.of(rows, topk, hidden, inter).at) |f, at| {
            @field(s, f) = .{ .buf = buf, .off = at };
        }
        return s;
    }
};

pub const Call = struct { rows: u32, hidden: u32, inter: u32, experts: u32, topk: u32, limit: f32, shared: bool };

fn forms(rows: u32) []const Counts {
    return switch (rows) {
        1 => &.{.one},
        2 => &.{ .two, .one },
        3 => &.{ .three, .one },
        else => &.{ .many, .one },
    };
}

/// A window's product from `x` to `out` that runs beside the first three steps of `experts`; `rot` is its scratch.
pub const Beside = struct {
    m: *const native.Matrix,
    x: Ref,
    rot: Ref,
    out: Ref,

    fn step(b: *const Beside, p: *const Pipes, e: mtl.ComputeEncoder, rows: u32, at: u2) void {
        const sums = b.rot.at(@as(usize, rows) * b.m.at.c * 4);
        switch (at) {
            0 => p.rotateInput(e, b.m, b.x, b.rot, rows, b.m.at.orig_c),
            1 => p.split(e, b.m, b.rot, sums, rows),
            else => p.splitOut(e, b.m, sums, b.out, rows, b.m.at.orig_r),
        }
    }
};

/// Every routed expert of one layer: `x` BF16 rows in, the weighted sum plus `shared` out. Ends without a barrier.
pub fn experts(p: *const Pipes, e: mtl.ComputeEncoder, w: *const native.Experts, x: Ref, picks: Ref, weights: Ref, shared: Ref, beside: ?Beside, out: Ref, s: Scratch, c: Call) void {
    const n = c.rows * c.topk;
    const slots = @min(n, c.experts);
    const a = MoeArgs{ .hidden = c.hidden, .inter = c.inter, .topk = c.topk, .pairs = n, .limit = c.limit };
    const words = Ref{ .buf = w.buf, .off = w.weights };
    const scales = Ref{ .buf = w.buf, .off = w.scales };
    const signs = Ref{ .buf = w.buf, .off = w.signs };
    const desc = Ref{ .buf = w.desc };

    if (beside) |*b| b.step(p, e, c.rows, 0);
    e.setPipeline(p.plan);
    bind(e, .{ picks, s.slots, s.nslots, s.pairs, s.where });
    e.setValue(PlanArgs{ .pairs = n, .experts = c.experts }, 5);
    for ([_]usize{ 4, 4, 32 }, 0..) |each, i| e.setThreadgroupMemory(std.mem.alignForward(usize, c.experts * each, 16), i);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
    e.barrier();

    const prompt = if (c.rows >= Prompt.routed_from) p.prompt else null;
    // a slot of c rows gives at most 1 + c / 64 cuts, and never more than c
    const cuts = .{ s.slots.at(n * 12), s.nslots.at(4) };
    const most = @min(n, slots + n / Prompt.rows);
    if (prompt) |t| {
        e.setPipeline(t.cut);
        bind(e, .{ s.slots, s.nslots, cuts[0], cuts[1] });
        e.setValue(CutArgs{ .slots = slots, .rows = n, .room = most }, 4);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(1, 1, 1));
    }
    if (beside) |*b| b.step(p, e, c.rows, 1);
    e.setPipeline(p.prep);
    bind(e, .{ x, s.slots, s.nslots, s.pairs, desc, signs, s.x_gate, s.x_up });
    e.setValue(a, 8);
    e.dispatchGroups(mtl.Size.of(c.hidden / 128, slots, 1), mtl.Size.of(32, 1, 1));
    e.barrier();

    if (beside) |*b| b.step(p, e, c.rows, 2);
    if (prompt) |t| {
        e.setPipeline(t.experts);
        for (0..2) |up| {
            bind(e, .{ words, scales, desc, cuts[0], cuts[1], s.x_gate, s.x_up, s.gate_up.at(up * n * c.inter * 4) });
            e.setValue(RowsArgs{ .k = c.hidden, .n = c.inter, .rows = n, .proj = @intCast(up), .experts = c.experts, .slots = most }, 8);
            e.dispatchGroups(mtl.Size.of(c.inter / 128, most, 1), mtl.Size.of(256, 1, 1));
        }
    } else for (forms(c.rows)) |form| {
        e.setPipeline(p.gate_up[@backingInt(form)]);
        bind(e, .{ words, scales, desc, s.slots, s.nslots, s.x_gate, s.x_up, s.gate_up });
        e.setValue(a, 8);
        e.dispatchGroups(mtl.Size.of(c.inter / 16, 1, 2 * slots), mtl.Size.of(256, 1, 1));
    }
    e.barrier();

    e.setPipeline(p.swiglu);
    bind(e, .{ s.gate_up, s.pairs, picks, desc, signs, s.act });
    e.setValue(a, 6);
    e.dispatchGroups(mtl.Size.of(c.inter / 128, n, 1), mtl.Size.of(32, 1, 1));
    e.barrier();

    if (prompt) |t| {
        e.setPipeline(t.experts);
        bind(e, .{ words, scales, desc, cuts[0], cuts[1], s.act, s.act, s.down });
        e.setValue(RowsArgs{ .k = c.inter, .n = c.hidden, .rows = n, .proj = 2, .experts = c.experts, .slots = most }, 8);
        e.dispatchGroups(mtl.Size.of(c.hidden / 128, most, 1), mtl.Size.of(256, 1, 1));
    } else for (forms(c.rows)) |form| {
        e.setPipeline(p.down[@backingInt(form)]);
        bind(e, .{ words, scales, desc, s.slots, s.nslots, s.act, s.down });
        e.setValue(a, 7);
        e.dispatchGroups(mtl.Size.of(c.hidden / 16, 1, slots), mtl.Size.of(192, 1, 1));
    }
    e.barrier();

    e.setPipeline(p.down_out);
    bind(e, .{ s.down, s.pairs, picks, desc, signs, s.out });
    e.setValue(a, 6);
    e.dispatchGroups(mtl.Size.of(c.hidden / 128, n, 1), mtl.Size.of(32, 1, 1));
    e.barrier();

    e.setPipeline(p.sum);
    bind(e, .{ s.out, s.where, weights, shared, out });
    e.setValue(SumArgs{ .hidden = c.hidden, .topk = c.topk, .has_shared = @intFromBool(c.shared) }, 5);
    e.dispatchThreads(mtl.Size.of(c.hidden, c.rows, 1), mtl.Size.of(256, 1, 1));
}
