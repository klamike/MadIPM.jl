# Fused `set_predictive_rhs!` and `set_correction_rhs!`
# (src/batch/madipm/kernels.jl): the four blocks of the right-hand side p in
# one kernel, one work-item per row,
#
#   px  .= -f .+ zl .- zu .- jacl
#   py  .= -c
#   pzl .= (xl_r .- x_lr) .* zl_r [.+ mu .- correction_lb]
#   pzu .= (xu_r .- x_ur) .* zu_r [.- mu .- correction_ub]
#
# where the bracketed terms are those of the corrector, with mu and the
# corrections broadcast as in the generic method (a number, or a matrix with
# singleton dimensions). Every entry of p is written, so the predictor needs no
# fill!.

# entry (i, j) of a broadcast operand
@inline _bcast(a::Number, i, j) = a
@inline _bcast(a::AbstractMatrix, i, j) = @inbounds a[ifelse(size(a, 1) == 1, 1, i), ifelse(size(a, 2) == 1, 1, j)]

function _rhs_kernel(p, primal_dual, lb, ub, mu, corr_lb, corr_ub, correction::Bool)
    i, j = _row_and_instance()
    @inbounds begin
        if i <= size(p.x, 1)
            p.x[i, j] = -primal_dual.f[i, j] + primal_dual.zl[i, j] - primal_dual.zu[i, j] - primal_dual.jacl[i, j]
        end
        if i <= size(p.y, 1)
            p.y[i, j] = -primal_dual.c[i, j]
        end
        if i <= size(p.zl, 1)
            v = (lb.xl[i, j] - lb.x[i, j]) * lb.zl[i, j]
            correction && (v = v + _bcast(mu, i, j) - _bcast(corr_lb, i, j))
            p.zl[i, j] = v
        end
        if i <= size(p.zu, 1)
            v = (ub.xu[i, j] - ub.x[i, j]) * ub.zu[i, j]
            correction && (v = v - _bcast(mu, i, j) - _bcast(corr_ub, i, j))
            p.zu[i, j] = v
        end
    end
    return nothing
end

function _fused_rhs!(s, mu, correction_lb, correction_ub, correction::Bool)
    full = MadNLP.full
    p = (; x = MadNLP.primal(s.p), y = MadNLP.dual(s.p), zl = MadNLP.dual_lb(s.p), zu = MadNLP.dual_ub(s.p))
    primal_dual = (; f = MadNLP.primal(s.f), zl = full(s.zl), zu = full(s.zu), jacl = full(s.jacl), c = full(s.c))
    nrows = max(size(p.x, 1), size(p.y, 1), size(p.zl, 1), size(p.zu, 1))
    _launch_per_row(_rhs_kernel, _backend(s), nrows, s.batch_size,
        p, primal_dual, _lower_rows(s), _upper_rows(s), mu, correction_lb, correction_ub, correction)
    return
end

function MadIPM.set_predictive_rhs!(
    s::MadIPM.UniformBatchMPCSolver{T, MT},
    kkt::MadIPM.AbstractBatchKKTSystem,
) where {T, MT <: AbstractGPUMatrix{T}}
    _fused_rhs!(s, zero(T), zero(T), zero(T), false)
end

# ind_lb and ind_ub are unused, as in the generic method
function MadIPM.set_correction_rhs!(
    s::MadIPM.UniformBatchMPCSolver{T, MT},
    kkt::MadIPM.AbstractBatchKKTSystem,
    mu, correction_lb, correction_ub, ind_lb, ind_ub,
) where {T, MT <: AbstractGPUMatrix{T}}
    _fused_rhs!(s, mu, correction_lb, correction_ub, true)
end
