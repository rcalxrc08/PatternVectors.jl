# Broadcast.flatten, whose flat function Julia 1.10 cannot infer beyond two levels of nesting: every element of a mixed
# broadcast such as w ./ (1 .+ x .^ 2) was then a dynamic call (FinancialFFT.jl#137, #39). Julia 1.11 rewrote it
# (JuliaLang/julia#43322): the same construction below for 1.10, Base's own from 1.11. Drop this file with Julia 1.10.
@static if VERSION >= v"1.11"
    const flatten_broadcast = Base.Broadcast.flatten
else
    # the argument N of the flat list, its index known to the compiler
    struct Pick{N} <: Function end
    (::Pick{N})(@nospecialize(args::Tuple)) where {N} = args[N]

    nested_args(::Tuple{}) = ()
    nested_args(args::Tuple) = (nested_arg(first(args))..., nested_args(Base.tail(args))...)
    nested_arg(bc::Base.Broadcast.Broadcasted) = nested_args(bc.args)
    nested_arg(x) = (x,)

    # For each argument of a node, the function that computes it from the whole flat list (a leaf picks its entry), and the
    # index of the next unused entry.
    @inline function make_pickers(args::Tuple, n::Int)
        head, n_head = make_picker(first(args), n)
        rest, n_rest = make_pickers(Base.tail(args), n_head)
        return (head, rest...), n_rest
    end
    make_pickers(::Tuple{}, n::Int) = (), n
    @inline make_picker(_, n::Int) = Pick{n}(), n + 1
    @inline function make_picker(bc::Base.Broadcast.Broadcasted, n::Int)
        pickers, n_next = make_pickers(bc.args, n)
        f = Base.maybeconstructor(bc.f)
        return ((args::Tuple) -> (@inline; f(pick_args(pickers, args)...))), n_next
    end
    @inline pick_args(pickers::Tuple, @nospecialize(args::Tuple)) = (first(pickers)(args), pick_args(Base.tail(pickers), args)...)
    pick_args(::Tuple{}, ::Tuple) = ()

    function flatten_broadcast(bc::Base.Broadcast.Broadcasted)
        any(arg -> arg isa Base.Broadcast.Broadcasted, bc.args) || return bc
        pickers = first(make_pickers(bc.args, 1))
        f = Base.maybeconstructor(bc.f)
        flat_f = (args...) -> (@inline; f(pick_args(pickers, args)...))
        return Base.Broadcast.Broadcasted(bc.style, flat_f, nested_args(bc.args), bc.axes)
    end
end
