# Fused kernels of the uniform batch MPC iteration on GPU arrays, written with
# KernelAbstractions' KernelInterface: one implementation for every GPU backend
# of KernelAbstractions. CPU arrays, and backends without the sub-group
# operations of the block reductions, keep the generic methods.
module MadIPMKernelAbstractionsExt

using LinearAlgebra: mul!
import GPUArraysCore: AbstractGPUMatrix
import KernelAbstractions: KernelInterface as KI
import MadNLP
import MadIPM

include("fused/common.jl")
include("fused/termination.jl")
include("fused/prediction.jl")
include("fused/solve_system.jl")
include("fused/factorize.jl")
include("fused/rhs.jl")
include("fused/apply_step.jl")
include("fused/update_step.jl")
include("fused/kkt.jl")

end
