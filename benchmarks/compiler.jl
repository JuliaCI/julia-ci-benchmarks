# Compiler throughput on fixed inputs: parsing, macro expansion, lowering, inference,
# LLVM and invalidation. This complements the TTFX suite, which measures whole packages:
# here the input never changes, so a difference is the compiler's own. Every sample works
# on code defined into a fresh module (in the untimed reset), so no cache hides the work.
module CompilerBench
using ..Driver

# Shared by the benchmarks below: paste this part first to run one of them in the REPL.
const SRC = read(joinpath(Driver.DATA_DIR, "compiler_workload.jl"), String)

fresh_module() = Module(:CompilerWorkload, true)

function load(src)
    m = fresh_module()
    Base.include_string(m, src, "workload.jl")
    return m
end
latest(m, name) = Base.invokelatest(getfield, m, name)
# One long function of straight-line arithmetic and branches (lower_large_function,
# llvm_large_function): little to infer, a lot for lowering and LLVM
function large_function_src()
    io = IOBuffer()
    println(io, "function big(x::Float64, y::Float64, n::Int)")
    r = SplitMix(1)
    for i in 1:300
        a, b = rand_int(r, 2, 0, i - 1)
        va = a == 0 ? "x" : "v$a"
        vb = b == 0 ? "y" : "v$b"
        k = i % 5
        if k == 0
            println(io, "    v$i = $va * $vb + $(i).5")
        elseif k == 1
            println(io, "    v$i = n > $i ? $va - $vb : $vb / ($va + 1.5)")
        elseif k == 2
            println(io, "    v$i = muladd($va, $(i % 7 + 1).0, $vb)")
        elseif k == 3
            println(io, "    v$i = ifelse($va < $vb, sqrt(abs($va)), $vb * $vb)")
        else
            println(io, "    v$i = $va + (n % $(i % 11 + 2)) * $vb")
        end
    end
    # Every statement feeds the result, as a balanced tree of binary additions
    sumtree(lo, hi) = lo == hi ? "v$lo" : "($(sumtree(lo, (lo + hi) ÷ 2)) + $(sumtree((lo + hi) ÷ 2 + 1, hi)))"
    println(io, "    return ", sumtree(1, 300))
    println(io, "end")
    return String(take!(io))
end
const BIG_SRC = large_function_src()
# Every top-level statement of `ex` lowered into a fresh module (define_methods,
# define_structs, eval_toplevel), so that a sample only evaluates them
lowered_in_fresh_module(ex) = (m = fresh_module(); (m, Any[Meta.lower(m, e) for e in ex.args if !(e isa LineNumberNode)]))
# End of the shared part.

parse_file_setup() = SRC
parse_file(src) = Meta.parseall(src)
bench(parse_file, parse_file_setup; ops = sizeof(SRC))

# The Ref holds the module to lower into, which reset makes fresh: lower_file(ex, Ref(fresh_module()))
lower_file_setup() = (Meta.parseall(SRC), Ref{Module}())
function lower_file(ex, mod_ref)
    n = 0
    for e in ex.args
        e isa LineNumberNode && continue
        n += length(string(typeof(Meta.lower(mod_ref[], e))))
    end
    n
end
bench(lower_file, lower_file_setup; reset = (ex, mod_ref) -> (mod_ref[] = fresh_module()))

# Lowering passes the workload touches lightly: closure conversion, keyword-method
# generation, destructuring, do-blocks, comprehensions and try/finally
const LOWER_SRC = """
function kwheavy(a, b = 2, c...; scale::Float64 = 1.0, offset = 0, flags::Tuple = (), kws...)
    (x, y), z = (a, b), length(c)
    (; p, q) = (p = x * scale, q = y + offset)
    f = (u; w = 1) -> u * w + p
    g = let p = p
        v -> begin
            acc = 0
            for i in 1:v
                acc += f(i; w = q) - z
            end
            acc
        end
    end
    r = map(1:10) do i
        try
            i % 3 == 0 && error("x")
            g(i)
        catch err
            -1
        finally
            z += 1
        end
    end
    m = [i * j for i in 1:4, j in 1:3 if isodd(i + j)]
    d = Dict(k => v for (k, v) in zip(string.(1:5), r))
    h(x::T) where {T<:Real} = x isa Integer ? x : round(Int, x)
    local t = 0
    while t < 10
        t += h(t + 0.6)
        t > 5 && break
    end
    return (; r, m, d, t, kws = values(kws), flags)
end
"""
lower_closures_kwargs_setup() = (Meta.parseall(LOWER_SRC), Ref{Module}())
function lower_closures_kwargs(ex, mod_ref)
    n = 0
    for _ in 1:4, e in ex.args
        e isa LineNumberNode && continue
        n += length(string(typeof(Meta.lower(mod_ref[], e))))
    end
    n
end
bench(lower_closures_kwargs, lower_closures_kwargs_setup; reset = (ex, mod_ref) -> (mod_ref[] = fresh_module()))

const MACRO_SRC = """
Base.@kwdef struct Options
    tol::Float64 = 1e-8
    maxiter::Int = 100
    name::String = "solver"
    verbose::Bool = false
end
function kernel!(y, x, a)
    @assert length(x) == length(y) "length mismatch"
    @inbounds @simd for i in eachindex(x, y)
        y[i] = muladd(a, x[i], y[i])
    end
    @. y = 2y + sin(x)^2 - a
    r = r"(\\d+)-(\\w+)"
    s = String(b"bytes") * raw"C:\\path"
    v = @view x[2:end]
    t = @elapsed sum(v)
    @debug "done" t
    return y, s, r, Options(; name = "x")
end
"""
macroexpand_block_setup() = (Meta.parseall(MACRO_SRC), Ref{Module}())
function macroexpand_block(ex, mod_ref)
    n = 0
    for _ in 1:20, e in ex.args
        e isa LineNumberNode && continue
        n += length(string(typeof(macroexpand(mod_ref[], e))))
    end
    n
end
bench(macroexpand_block, macroexpand_block_setup; reset = (ex, mod_ref) -> (mod_ref[] = fresh_module()))

# Inference and optimization of every entry point of a freshly defined workload
const SIGS = [
    (:simulate, Tuple{Int,Int}), (:word_freq, Tuple{String}), (:render_table, Tuple{Vector{NamedTuple{(:a, :b),Tuple{Int,String}}}}),
    (:matrix_stats, Tuple{Matrix{Float64}}), (:parse_records, Tuple{Vector{String}}),
    (:closures_and_generators, Tuple{Vector{Float64}}), (:try_paths, Tuple{Vector{Any}}),
    (:grid_sum, Tuple{Any}), (:run_all, Tuple{}),
]
# The Ref holds the freshly loaded workload, which reset reloads: infer_workload(Ref(load(SRC)))
infer_workload_setup() = Ref{Module}()
function infer_workload(workload_ref)
    n = 0
    for (name, sig) in SIGS
        n += length(Base.invokelatest(code_typed, latest(workload_ref[], name), sig))
    end
    n
end
bench(infer_workload, infer_workload_setup; reset = workload_ref -> (workload_ref[] = load(SRC)), seconds = 1.0)

# Base's generic code inferred anew for a type that did not exist before: show, sort,
# broadcast, Dict, iteration. This is most of what a package's first use costs.
const NEWTYPE_SRC = """
struct Item
    id::Int
    w::Float64
    tag::Symbol
end
Base.isless(a::Item, b::Item) = isless(a.w, b.w)
function exercise(v::Vector{Item})
    d = Dict{Item,Int}()
    for (i, x) in enumerate(v)
        d[x] = i
    end
    s = sort(v)
    ws = map(x -> x.w, s) .* 2 .+ 1
    io = IOBuffer()
    show(io, MIME"text/plain"(), first(s, 2))
    show(io, d)
    return length(d), sum(ws), sum(x -> x.id, Iterators.filter(x -> x.tag === :a, v)), position(io)
end
"""
infer_base_new_type_setup() = Ref{Module}()
function infer_base_new_type(workload_ref)
    m = workload_ref[]
    T = latest(m, :Item)
    length(Base.invokelatest(code_typed, latest(m, :exercise), Tuple{Vector{T}}))
end
bench(infer_base_new_type, infer_base_new_type_setup; reset = workload_ref -> (workload_ref[] = load(NEWTYPE_SRC)), seconds = 1.0)

# The first call of the workload: inference, optimization, LLVM and the JIT
first_call_setup() = Ref{Module}()
first_call(workload_ref) = length(Base.invokelatest(latest(workload_ref[], :run_all)))
bench(first_call, first_call_setup; reset = workload_ref -> (workload_ref[] = load(SRC)), seconds = 1.0)

lower_large_function_setup() = (Meta.parse(BIG_SRC), Ref{Module}())
lower_large_function(ex, mod_ref) = length(string(typeof(Meta.lower(mod_ref[], ex))))
bench(lower_large_function, lower_large_function_setup; reset = (ex, mod_ref) -> (mod_ref[] = fresh_module()))

llvm_large_function_setup() = Ref{Module}()
llvm_large_function(workload_ref) = Base.invokelatest(latest(workload_ref[], :big), 1.5, 2.5, 150)
bench(llvm_large_function, llvm_large_function_setup; reset = workload_ref -> (workload_ref[] = load(BIG_SRC)), seconds = 1.0)

# 8x8 matrix products on tuples, fully unrolled into one basic block of thousands of
# instructions. Some of LLVM's work on a block (the SLP vectorizer's above all) grows
# faster than the block, which the large function above is too small to show.
function unrolled_block_src(n)
    entry(i, j) = join(("A[$(i + n * (k - 1))] * B[$(k + n * (j - 1))]" for k in 1:n), " + ")
    entries = join((entry(i, j) for j in 1:n for i in 1:n), ",\n    ")
    return """
    @inline mm(A::NTuple{$(n * n),Float64}, B::NTuple{$(n * n),Float64}) = (
        $entries,)
    function mat3(A, B)
        X, Y = mm(mm(A, B), A), mm(B, A)
        return ntuple(i -> X[i] + Y[i], Val($(n * n)))
    end
    """
end
const UNROLLED_SRC = unrolled_block_src(8)
function llvm_unrolled_block_setup()
    r = SplitMix(385)
    return Tuple(rand_f64(r, 64, -1, 1)), Tuple(rand_f64(r, 64, -1, 1)), Ref{Module}()
end
llvm_unrolled_block(A, B, workload_ref) = Base.invokelatest(latest(workload_ref[], :mat3), A, B)
bench(llvm_unrolled_block, llvm_unrolled_block_setup;
      reset = (A, B, workload_ref) -> (workload_ref[] = load(UNROLLED_SRC)), seconds = 2.0)

# Inserting a method that 400 compiled callers depend on: method table insertion,
# backedge traversal and invalidation
const INVALIDATE_SRC = """
struct Thing end
g(x) = 1
""" * join(("caller$i(x) = g(x) + $i" for i in 1:400), "\n")
function prepare_invalidate()
    m = load(INVALIDATE_SRC)
    T = latest(m, :Thing)
    for i in 1:400
        Base.invokelatest(latest(m, Symbol("caller", i)), Base.invokelatest(T))
    end
    return m
end
method_invalidate_setup() = Ref{Module}()
function method_invalidate(workload_ref)
    m = workload_ref[]
    Core.eval(m, :(g(::Thing) = 2))
    m
end
bench(method_invalidate, method_invalidate_setup; reset = workload_ref -> (workload_ref[] = prepare_invalidate()), seconds = 1.0)

# Many short parses, as the REPL, Pluto and string macros do them: the parser's setup per
# call weighs as much as the parsing
const SHORT_EXPRS = ["x + 1", "f(a, b; c = 2)", "[i^2 for i in 1:10 if isodd(i)]", "a.b.c[1, end]",
                     "\"str \$x and \$(y + 1)\"", "function f(x) x end", "x -> x^2", "@time foo()",
                     "let a = 1; a end", "A[1, :] .= 2", "1:2:10", "Int[1, 2, 3]", "(a = 1, b = 2)",
                     "x::Int", "if a; b else c end", "try f() catch e end", "using Foo: bar", "raw\"x\\y\"",
                     "0x1f + 1e-3 * 2im", "struct P{T} x::T end"]
parse_short_setup() = repeat(SHORT_EXPRS, 50)
parse_short(strs) = map(Meta.parse, strs)
bench(parse_short, parse_short_setup; instr_tolerance = 0.02, ops = 1000)

# Method definitions evaluated one by one, lowered in the untimed reset: jl_method_def,
# signature checks and insertion into method tables that grow to 8 methods each
const METHODS_SRC = join(["f$(i % 40)(x::$(("Int", "Float64", "AbstractString", "Vector{T} where T", "Any",
                                            "Tuple{Int,Vararg{Int}}", "Type{<:Real}", "Union{Nothing,Symbol}")[1 + i ÷ 40]), y) = $i"
                          for i in 0:319], "\n")
define_methods_setup() = (Meta.parseall(METHODS_SRC), Ref{Any}())
function define_methods(_, state)
    m, thunks = state[]
    for t in thunks
        Core.eval(m, t)
    end
    return m
end
bench(define_methods, define_methods_setup; instr_tolerance = 0.03, ops = 320, seconds = 1.0, reset = (ex, state) -> (state[] = lowered_in_fresh_module(ex)))

# Type definitions evaluated one by one, lowered in the untimed reset: jl_new_datatype,
# field types and layout, the type cache, and the default constructors' methods
const STRUCTS_SRC = join(["""
    struct S$i{T<:Real}
        a::T
        b::Vector{T}
        c::Union{Nothing,String}
    end
    mutable struct M$i
        x::Int
        const y::Float64
        z::Any
    end
    abstract type A$i <: Number end
    """ for i in 1:20], "\n")
define_structs_setup() = (Meta.parseall(STRUCTS_SRC), Ref{Any}())
function define_structs(_, state)
    m, thunks = state[]
    for t in thunks
        Core.eval(m, t)
    end
    return m
end
bench(define_structs, define_structs_setup; ops = 60, seconds = 1.0, reset = (ex, state) -> (state[] = lowered_in_fresh_module(ex)))

# Top-level statements without loops, which run in the interpreter rather than being
# compiled: global assignments, constants, calls into Base, conditionals. Lowered in the
# untimed reset.
const TOPLEVEL_SRC = join(["""
    a$i = $(i == 1 ? 0 : "a$(i-1)") + $i
    const c$i = (a$i, "s$i")
    v$i = [a$i, 2a$i]
    push!(v$i, length(c$i[2]))
    t$i = typeof(c$i)
    isodd(a$i) && (b$i = v$i[end])
    """ for i in 1:150], "\n")
eval_toplevel_setup() = (Meta.parseall(TOPLEVEL_SRC), Ref{Any}())
function eval_toplevel(_, state)
    m, thunks = state[]
    for t in thunks
        Core.eval(m, t)
    end
    return m
end
bench(eval_toplevel, eval_toplevel_setup; instr_tolerance = 0.04, ops = 900, seconds = 1.0, reset = (ex, state) -> (state[] = lowered_in_fresh_module(ex)))

end
