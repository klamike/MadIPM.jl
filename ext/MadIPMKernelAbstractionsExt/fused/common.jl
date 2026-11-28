# Fused kernels for the uniform batch MPC iteration on GPU arrays.
#
# Each file of this directory replaces one step of the generic batch code
# (src/batch/madipm) by one or two kernel launches, instead of a sequence of
# broadcasts, `batch_mapreduce!` calls and small kernels. Most kernels run one
# work-group per instance (column j = group id): each work-item accumulates a
# strided share of the rows, then the work-group reduces the partial results
# (as in MadNLP#736). A fused method falls back to the generic method (by
# `invoke`) only where the fused path does not apply.
#
# The kernels are plain functions launched with KernelInterface (KI), the
# backend interface of KernelAbstractions: `KI.@launch launch = false` compiles
# a kernel without launching it, so that the size of the work-groups can be
# bounded by what its registers allow (`KI.max_work_group_size(kernel)`).
#
# This file holds the machinery shared by the fused kernels.

# index of the work-item in its work-group, and size of the work-group
@inline _local_id() = KI.get_local_id(Int32).x
@inline _local_size() = KI.get_local_size(Int32).x

"""
    @block_stride for i in 1:n
        body
    end

Run `body` for the rows `i = l, l + L, l + 2L, ...` up to `n`, where `l` is the
index of the work-item in its work-group and `L` the size of the work-group:
the share of the rows of one work-item in a one-group-per-instance kernel. The
rows of each work-item are visited in increasing order.
"""
macro block_stride(loop)
    Meta.isexpr(loop, :for) || error("@block_stride: expected a for loop")
    iter, body = loop.args
    i, range = iter.args
    Meta.isexpr(range, :call) && range.args[1] === :(:) && range.args[2] == 1 ||
        error("@block_stride: expected `for i in 1:n`")
    n = range.args[3]
    return esc(quote
        $i = $_local_id()
        while $i <= $n
            $body
            $i += $_local_size()
        end
    end)
end

# Work-group reduction of one value per work-item: a reduction within each
# sub-group, one slot per sub-group in local memory, and a reduction of the
# slots by the first sub-group. The result is valid in work-item 1 (the other
# sub-groups skip the last step, hence `supports_independent_subgroups` in
# `_has_block_reduce`). Each call site has its own
# slots, so the calls must be written out one by one (a loop or an `ntuple`
# over a closure would share them between calls, without a barrier in
# between). The launch keeps at most `_MAX_SUB_GROUPS` sub-groups, and at most
# as many as a sub-group has lanes (see `_launch_per_instance`).
const _MAX_SUB_GROUPS = 32
@inline function _block_reduce(op, v::T, neutral::T) where {T}
    slots = KI.localmemory(T, Val(_MAX_SUB_GROUPS))
    lane = KI.get_sub_group_local_id(Int32)
    v = KI.sub_group_reduce(op, v)
    lane == Int32(1) && (@inbounds slots[KI.get_sub_group_id(Int32)] = v)
    KI.barrier()
    if KI.get_sub_group_id(Int32) == Int32(1)
        v = lane <= KI.get_num_sub_groups(Int32) ? @inbounds(slots[lane]) : neutral
        v = KI.sub_group_reduce(op, v)
    end
    return v
end
@inline _block_sum(v) = _block_reduce(+, v, zero(v))
@inline _block_max(v) = _block_reduce(max, v, zero(v))  # of values >= 0
@inline _block_min(v) = _block_reduce(min, v, oftype(v, Inf))

# whether the block reductions apply to the backend: sub-groups in a linear
# layout (`_launch_per_instance` bounds their number), that can run collectives
# independently (only the first one reduces the slots), and shuffles of T
_has_block_reduce(backend, ::Type{T}) where {T} =
    KI.supports_subgroups(backend) && KI.supports_linear_subgroups(backend) &&
    KI.supports_independent_subgroups(backend) && KI.supports_shuffle(backend, T)
_has_block_reduce(s::MadIPM.UniformBatchMPCSolver{T}) where {T} = _has_block_reduce(_backend(s), T)

_backend(s) = KI.get_backend(s.workspace.active_mask)

# row i and instance j of a kernel with one work-item per row (groups of rows
# along x, one instance per group along y)
@inline function _row_and_instance()
    g = KI.get_group_id(Int32)
    return (g.x - Int32(1)) * _local_size() + _local_id(), g.y
end

# work-items of the one-group-per-instance kernels: enough to cover the longest
# vector of the problem, up to 1024
_fused_threads(s) = min(1024, max(64, 32 * cld(s.kkt.n_tot + s.kkt.m, 32 * 8)))

# Work-group size of a one-group-per-instance kernel `k`: at most `threads`
# and what the registers of `k` allow; with sub-groups, a multiple of their
# width W, and at most min(W, _MAX_SUB_GROUPS) of them (`_block_reduce`).
function _block_threads(backend, k, threads)
    threads = min(threads, KI.max_work_group_size(k))
    KI.supports_subgroups(backend) || return threads
    w = KI.sub_group_size(backend)
    threads = min(threads, w * min(w, _MAX_SUB_GROUPS))
    return max(w, w * (threads ÷ w))
end

# launch a one-group-per-instance kernel with at most the work-items its
# registers allow
function _launch_per_instance(f, s, args...)
    backend = _backend(s)
    k = KI.@launch backend launch = false f(args...)
    k(args...; numgroups = s.batch_size, workgroupsize = _block_threads(backend, k, _fused_threads(s)))
    return
end

# launch a one-work-item-per-row kernel over `nrows` rows and `batch_size` instances
function _launch_per_row(f, backend, nrows, batch_size, args...)
    KI.@launch backend numgroups = (cld(nrows, 256), batch_size) workgroupsize = 256 f(args...)
    return
end

# The bounded rows and their steps, with the names of the generic code
# (x_lr = lower(x), xl_r = lower(xl), zl_r = lower(zl), dx_lr = xp_lr(d), ...).
# The kernels take these NamedTuples of views instead of one argument per view.
_lower_rows(s) = (; x = MadIPM.lower(s.x), xl = MadIPM.lower(s.xl), zl = MadIPM.lower(s.zl))
_upper_rows(s) = (; x = MadIPM.upper(s.x), xu = MadIPM.upper(s.xu), zu = MadIPM.upper(s.zu))
_lower_rows(s, d) = (; _lower_rows(s)..., dx = MadIPM.xp_lr(d), dzl = MadNLP.dual_lb(d))
_upper_rows(s, d) = (; _upper_rows(s)..., dx = MadIPM.xp_ur(d), dzu = MadNLP.dual_ub(d))

# The fraction-to-the-boundary steps of `get_fraction_to_boundary_step!` with
# tau = 1 (both callers fill ws.tau with 1, and the factor tau is exact), for
# instance j, reduced over the work-group: (alpha_xl, alpha_zl, alpha_xu,
# alpha_zu), valid in work-item 1. An empty bound set gives Inf here; the caller sets it to 1.
@inline function _block_fraction_to_boundary(lb, ub, j)
    T = eltype(lb.x)
    alpha_xl = alpha_zl = alpha_xu = alpha_zu = T(Inf)
    @inbounds begin
        @block_stride for i in 1:size(lb.x, 1)
            dx = lb.dx[i, j]
            dx < zero(T) && (alpha_xl = min(alpha_xl, (-lb.x[i, j] + lb.xl[i, j]) / dx))
            dz = lb.dzl[i, j]
            dz < zero(T) && (alpha_zl = min(alpha_zl, -lb.zl[i, j] / dz))
        end
        @block_stride for i in 1:size(ub.x, 1)
            dx = ub.dx[i, j]
            dx > zero(T) && (alpha_xu = min(alpha_xu, (-ub.x[i, j] + ub.xu[i, j]) / dx))
            dz = ub.dzu[i, j]
            zu = ub.zu[i, j]
            (dz < zero(T) && zu + dz < zero(T)) && (alpha_zu = min(alpha_zu, -zu / dz))
        end
    end
    alpha_xl = _block_min(alpha_xl)
    alpha_zl = _block_min(alpha_zl)
    alpha_xu = _block_min(alpha_xu)
    alpha_zu = _block_min(alpha_zu)
    return alpha_xl, alpha_zl, alpha_xu, alpha_zu
end
