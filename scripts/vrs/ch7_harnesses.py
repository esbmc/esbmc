#!/usr/bin/env python3
"""Write the Challenge 7 (atomic types) harness crates for the native Rust
frontend, one directory per harness, each with a main.rs.

Part 1: `Atomic*::from_ptr` on `AtomicBool`, the ten integer atomics
(`u8..u64`, `usize`, `i8..i64`, `isize`) and `AtomicPtr<T>` for pointees of
size 0, 1, 2, 4 and 12. A pass crate passes a valid, aligned pointer to a
nondeterministic value, reads it through the atomic and writes it through the
atomic. A `_fail` crate passes a null, misaligned, one-past-the-end or dangling
pointer and uses the result as an atomic; the `unused` forms never use it, so
they test the precondition of `from_ptr` itself.

Part 2: the safe methods that reach `atomic_store`, `atomic_load`,
`atomic_swap`, `atomic_add`, `atomic_sub`, `atomic_and`, `atomic_nand`,
`atomic_or`, `atomic_xor`, `atomic_max`/`atomic_umax`, `atomic_min`/`atomic_umin`
and `atomic_compare_exchange(_weak)`: `store`, `load`, `swap`, `fetch_add`,
`fetch_sub`, `fetch_and`, `fetch_nand`, `fetch_or`, `fetch_xor`, `fetch_max`,
`fetch_min`, `compare_exchange`, `compare_exchange_weak`. The ordering is
nondeterministic over the orderings the method accepts (as `kani::any` on an
`Ordering` would be), so one crate reaches the `atomic_*_relaxed`, `_acquire`,
`_release`, `_acqrel` and `_seqcst` intrinsics of Part 3. The result and the
final value are compared with plain arithmetic on the initial value. The
panicking ordering of `store`, `load` and the failure ordering of
`compare_exchange` are `_fail` crates.

`AtomicU128` and `AtomicI128` are not written: rustc's x86_64-unknown-linux-gnu
target has no `target_has_atomic = "128"`, so the types do not exist there
(`no AtomicU128 in sync::atomic`), whatever the frontend admits.

These are not Kani's contracts, and the frontend is single-threaded, so data
races are not modelled. CBMC and Kani were not run: "expected" is the
challenge text's verdict.

usage: ch7_harnesses.py <output directory>
"""
import sys
from pathlib import Path

INTS = ["u8", "u16", "u32", "u64", "usize", "i8", "i16", "i32", "i64", "isize"]
ALL = INTS
BITS = {"u8": 8, "u16": 16, "u32": 32, "u64": 64, "usize": 64,
        "i8": 8, "i16": 16, "i32": 32, "i64": 64, "isize": 64}
SIZE = {t: BITS[t] // 8 for t in INTS}


def atomic(t):
    return "Atomic" + t[0].upper() + t[1:]


HEAD = "use std::sync::atomic::{{{}, Ordering}};\n\n"

ANY_ALL = """fn ord_all() -> Ordering {
    match esbmc::any_u8() % 5 {
        0 => Ordering::Relaxed,
        1 => Ordering::Release,
        2 => Ordering::Acquire,
        3 => Ordering::AcqRel,
        _ => Ordering::SeqCst,
    }
}

"""
ANY_LOAD = """fn ord_load() -> Ordering {
    match esbmc::any_u8() % 3 {
        0 => Ordering::Relaxed,
        1 => Ordering::Acquire,
        _ => Ordering::SeqCst,
    }
}

"""
ANY_STORE = """fn ord_store() -> Ordering {
    match esbmc::any_u8() % 3 {
        0 => Ordering::Relaxed,
        1 => Ordering::Release,
        _ => Ordering::SeqCst,
    }
}

"""


def uses(t, helper):
    return HEAD.format(atomic(t)) + {"all": ANY_ALL, "load": ANY_LOAD,
                                     "store": ANY_STORE}[helper]


# (method, ordering helper, body using a (initial), b (operand), A (atomic))
RMW = {
    "swap": ("all", "assert!(x.swap(b, o) == a);\n    assert!(x.load(Ordering::SeqCst) == b);"),
    "fetch_add": ("all", "assert!(x.fetch_add(b, o) == a);\n    assert!(x.load(Ordering::SeqCst) == a.wrapping_add(b));"),
    "fetch_sub": ("all", "assert!(x.fetch_sub(b, o) == a);\n    assert!(x.load(Ordering::SeqCst) == a.wrapping_sub(b));"),
    "fetch_and": ("all", "assert!(x.fetch_and(b, o) == a);\n    assert!(x.load(Ordering::SeqCst) == (a & b));"),
    "fetch_nand": ("all", "assert!(x.fetch_nand(b, o) == a);\n    assert!(x.load(Ordering::SeqCst) == !(a & b));"),
    "fetch_or": ("all", "assert!(x.fetch_or(b, o) == a);\n    assert!(x.load(Ordering::SeqCst) == (a | b));"),
    "fetch_xor": ("all", "assert!(x.fetch_xor(b, o) == a);\n    assert!(x.load(Ordering::SeqCst) == (a ^ b));"),
    "fetch_max": ("all", "assert!(x.fetch_max(b, o) == a);\n    assert!(x.load(Ordering::SeqCst) == a.max(b));"),
    "fetch_min": ("all", "assert!(x.fetch_min(b, o) == a);\n    assert!(x.load(Ordering::SeqCst) == a.min(b));"),
    "store": ("store", "x.store(b, o);\n    assert!(x.load(Ordering::SeqCst) == b);"),
    "load": ("load", "assert!(x.load(o) == a);\n    assert!(x.load(Ordering::SeqCst) == a);"),
}


def rmw(t, name):
    helper, body = RMW[name]
    return (uses(t, helper) + f"""fn main() {{
    let a = esbmc::any_{t}();
    let b = esbmc::any_{t}();
    let o = ord_{helper}();
    let x = {atomic(t)}::new(a);
    {body}
}}
""")


def cas(t, weak):
    meth = "compare_exchange_weak" if weak else "compare_exchange"
    if weak:
        check = """match r {
        Ok(p) => {
            assert!(p == a && a == e);
            assert!(x.load(Ordering::SeqCst) == n);
        }
        Err(p) => {
            assert!(p == a);
            assert!(x.load(Ordering::SeqCst) == a);
        }
    }"""
    else:
        check = """if a == e {
        assert!(r == Ok(a));
        assert!(x.load(Ordering::SeqCst) == n);
    } else {
        assert!(r == Err(a));
        assert!(x.load(Ordering::SeqCst) == a);
    }"""
    return (uses(t, "all") + ANY_LOAD + f"""fn main() {{
    let a = esbmc::any_{t}();
    let e = esbmc::any_{t}();
    let n = esbmc::any_{t}();
    let x = {atomic(t)}::new(a);
    let r = x.{meth}(e, n, ord_all(), ord_load());
    {check}
}}
""")


def panic_fail(t, which):
    """rustc's `invalid_atomic_ordering` lint rejects a literal invalid
    ordering, so the ordering is a nondeterministic choice of the invalid ones."""
    bad = {"store": ("Acquire", "AcqRel"), "load": ("Release", "AcqRel"),
           "cas": ("Release", "AcqRel")}[which]
    call = {"store": "x.store(0, o)", "load": "let _ = x.load(o)",
            "cas": "let _ = x.compare_exchange(0, 1, Ordering::SeqCst, o)"}[which]
    return HEAD.format(atomic(t)) + f"""fn bad() -> Ordering {{
    if esbmc::any_bool() {{
        Ordering::{bad[0]}
    }} else {{
        Ordering::{bad[1]}
    }}
}}

fn main() {{
    let x = {atomic(t)}::new(esbmc::any_{t}());
    let o = bad();
    {call};
}}
"""


def from_ptr_pass(t):
    return HEAD.format(atomic(t)) + f"""fn main() {{
    let mut x = esbmc::any_{t}();
    let v = x;
    let a = unsafe {{ {atomic(t)}::from_ptr(&mut x) }};
    assert!(a.load(Ordering::SeqCst) == v);
    let b = esbmc::any_{t}();
    a.store(b, Ordering::SeqCst);
    assert!(x == b);
}}
"""


def from_ptr_fail(t, kind):
    A = atomic(t)
    use = {"": "    let _ = a.load(Ordering::SeqCst);\n", "_unused": ""}
    out = []
    for suffix, tail in use.items():
        if kind == "null":
            setup = f"    let p: *mut {t} = std::ptr::null_mut();\n"
        elif kind == "misaligned":
            setup = (f"    let mut buf = [0u64; 4];\n"
                     f"    let p = unsafe {{ (buf.as_mut_ptr() as *mut u8).add(1) as *mut {t} }};\n")
        elif kind == "oob":
            setup = (f"    let mut buf = [esbmc::any_{t}(); 2];\n"
                     f"    let p = unsafe {{ buf.as_mut_ptr().add(2) }};\n")
        else:
            setup = (f"    let p = {{\n        let mut x = esbmc::any_{t}();\n"
                     f"        &mut x as *mut {t}\n    }};\n")
        out.append((suffix, HEAD.format(A) + "fn main() {\n" + setup +
                    f"    let a = unsafe {{ {A}::from_ptr(p) }};\n" + tail + "}\n"))
    return out


def bool_crates():
    H = HEAD.format("AtomicBool")
    c = {}
    c["bool_from_ptr_pass"] = H + """fn main() {
    let mut x = esbmc::any_bool();
    let v = x;
    let a = unsafe { AtomicBool::from_ptr(&mut x) };
    assert!(a.load(Ordering::SeqCst) == v);
    let b = esbmc::any_bool();
    a.store(b, Ordering::SeqCst);
    assert!(x == b);
}
"""
    c["bool_from_ptr_null_fail"] = H + """fn main() {
    let p: *mut bool = std::ptr::null_mut();
    let a = unsafe { AtomicBool::from_ptr(p) };
    let _ = a.load(Ordering::SeqCst);
}
"""
    c["bool_from_ptr_dangling_fail"] = H + """fn main() {
    let p = {
        let mut x = esbmc::any_bool();
        &mut x as *mut bool
    };
    let a = unsafe { AtomicBool::from_ptr(p) };
    let _ = a.load(Ordering::SeqCst);
}
"""
    c["bool_from_ptr_oob_fail"] = H + """fn main() {
    let mut buf = [esbmc::any_bool(); 2];
    let p = unsafe { buf.as_mut_ptr().add(2) };
    let a = unsafe { AtomicBool::from_ptr(p) };
    let _ = a.load(Ordering::SeqCst);
}
"""
    ops = {
        "swap": "assert!(x.swap(b, Ordering::SeqCst) == a);\n    assert!(x.load(Ordering::SeqCst) == b);",
        "fetch_and": "assert!(x.fetch_and(b, Ordering::SeqCst) == a);\n    assert!(x.load(Ordering::SeqCst) == (a & b));",
        "fetch_nand": "assert!(x.fetch_nand(b, Ordering::SeqCst) == a);\n    assert!(x.load(Ordering::SeqCst) == !(a & b));",
        "fetch_or": "assert!(x.fetch_or(b, Ordering::SeqCst) == a);\n    assert!(x.load(Ordering::SeqCst) == (a | b));",
        "fetch_xor": "assert!(x.fetch_xor(b, Ordering::SeqCst) == a);\n    assert!(x.load(Ordering::SeqCst) == (a ^ b));",
        "fetch_not": "assert!(x.fetch_not(Ordering::SeqCst) == a);\n    assert!(x.load(Ordering::SeqCst) == !a);",
        "store": "x.store(b, Ordering::SeqCst);\n    assert!(x.load(Ordering::SeqCst) == b);",
        "compare_exchange": "let r = x.compare_exchange(b, !a, Ordering::SeqCst, Ordering::Relaxed);\n    if a == b {\n        assert!(r == Ok(a));\n        assert!(x.load(Ordering::SeqCst) == !a);\n    } else {\n        assert!(r == Err(a));\n        assert!(x.load(Ordering::SeqCst) == a);\n    }",
    }
    for k, body in ops.items():
        c["bool_" + k] = H + f"""fn main() {{
    let a = esbmc::any_bool();
    let b = esbmc::any_bool();
    let x = AtomicBool::new(a);
    {body}
}}
"""
    return c


def ptr_crates():
    c = {}
    H = "use std::sync::atomic::{AtomicPtr, Ordering};\n\n"
    pointees = {"zst": ("()", "()"), "u8": ("u8", "7u8"), "u16": ("u16", "7u16"),
                "u32": ("u32", "7u32"),
                "s12": ("S12", "S12 { a: 1, b: 2, c: 3 }")}
    pre = "#[derive(Clone, Copy)]\nstruct S12 {\n    a: u32,\n    b: u32,\n    c: u32,\n}\n\n"
    for k, (ty, val) in pointees.items():
        c[f"atomic_ptr_from_ptr_{k}_pass"] = H + (pre if k == "s12" else "") + f"""fn main() {{
    let mut obj: {ty} = {val};
    let mut slot: *mut {ty} = &mut obj;
    let p = unsafe {{ AtomicPtr::from_ptr(&mut slot) }};
    assert!(p.load(Ordering::SeqCst) == slot);
    let mut other: {ty} = {val};
    let q: *mut {ty} = &mut other;
    p.store(q, Ordering::SeqCst);
    assert!(slot == q);
    assert!(p.swap(&mut obj, Ordering::SeqCst) == q);
}}
"""
        c[f"atomic_ptr_from_ptr_{k}_null_fail"] = H + (pre if k == "s12" else "") + f"""fn main() {{
    let p: *mut *mut {ty} = std::ptr::null_mut();
    let a = unsafe {{ AtomicPtr::from_ptr(p) }};
    let _ = a.load(Ordering::SeqCst);
}}
"""
    return c


def write(out, name, text):
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "main.rs").write_text(text)


def main():
    out = Path(sys.argv[1])
    for t in INTS:
        for name in RMW:
            write(out, f"atomic_{name}_{t}", rmw(t, name))
        write(out, f"atomic_compare_exchange_{t}", cas(t, False))
        write(out, f"atomic_compare_exchange_weak_{t}", cas(t, True))
        for which in ["store", "load", "cas"]:
            write(out, f"atomic_{which}_{t}_panic_fail", panic_fail(t, which))
        write(out, f"atomic_from_ptr_{t}_pass", from_ptr_pass(t))
        kinds = ["null", "oob", "dangling"] + (["misaligned"] if SIZE[t] > 1 else [])
        for kind in kinds:
            for suffix, text in from_ptr_fail(t, kind):
                write(out, f"atomic_from_ptr_{t}_{kind}{suffix}_fail", text)
    for d in (bool_crates, ptr_crates):
        for name, text in d().items():
            write(out, name, text)


if __name__ == "__main__":
    main()
