"""Write the history of a calculation as a Graphviz file, with every value and gradient."""


def to_dot(result):
    show = lambda x: f"{float(x):.4g}" if x.size == 1 else "×".join(map(str, x.shape))
    out = ["digraph { rankdir=LR;"]
    for t in result.history():
        title = t.name or ("" if t.op else "number")
        label = (f"{title}\\n" if title else "") + f"value {show(t.data)}\\ngradient {show(t.grad)}"
        colour = 'fillcolor="#fff4e5",color="#c2571a"' if not t.op else 'fillcolor="#e8f5ec",color="#2e7d4f"' if t is result else ""
        out.append(f'n{id(t)} [label="{label}",{colour}];')
        if t.op:
            out.append(f'o{id(t)} [label="{t.op}",shape=circle,style=filled,fillcolor="#f2f2f2",color="#888888",margin="0.02"]; o{id(t)} -> n{id(t)};')
            out += [f"n{id(p)} -> o{id(t)};" for p in t.parents]
    return "\n".join(out + ["}"])
