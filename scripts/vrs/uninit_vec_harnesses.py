#!/usr/bin/env python3
"""Write harness crates that read elements of a `Vec` after `Vec::set_len`, one
directory per harness, each with a main.rs.

A crate allocates a `Vec` of capacity 3, writes its first `n` elements (`n` is
nondeterministic) without a safe method, sets the length and reads an element at
a nondeterministic position. The length is `n`, or `n + 1` in a crate whose name
ends in `_fail`: the last element is then uninitialised, and reading it is
undefined behaviour ("Safety" of `Vec::set_len`). Nothing is copied from the
standard library, and every crate is bounded and monomorphic.

usage: uninit_vec_harnesses.py <output directory>
"""
import sys
from pathlib import Path

# The element type and a value of it.
TYPES = {
    "u8": ("u8", "7"),
    "u32": ("u32", "7"),
    "padded": ("(u8, u32)", "(7, 8)"),
    "array": ("[u16; 3]", "[7, 8, 9]"),
}
WRITERS = {
    "write": "for i in 0..3 {{ if i < n {{ v.as_mut_ptr().add(i).write({value}); }} }}",
    "assign": "for i in 0..3 {{ if i < n {{ *v.as_mut_ptr().add(i) = {value}; }} }}",
    "copy": "std::ptr::copy_nonoverlapping([{value}; 3].as_ptr(), v.as_mut_ptr(), n);",
    "spare": "for i in 0..3 {{ if i < n {{ v.spare_capacity_mut()[i].write({value}); }} }}",
}
READERS = {
    "index": "v[k]",
    "read": "unsafe { v.as_ptr().add(k).read() }",
    "deref": "unsafe { *v.as_ptr().add(k) }",
    "unchecked": "unsafe { *v.get_unchecked(k) }",
    "pop": "v.pop().unwrap()",
    "last": "*v.last().unwrap()",
    "swap_remove": "v.swap_remove(k)",
}
CRATE = """fn main() {{
    let n = esbmc::any_usize();
    esbmc::assume({bound});
    let mut v: Vec<{ty}> = Vec::with_capacity(3);
    unsafe {{
        {write}
        v.set_len({length});
    }}
    let k = esbmc::any_usize();
    esbmc::assume(k < v.len());
    let x = {read};
    assert!(x == {value});
}}
"""


def main():
    out = Path(sys.argv[1])
    for type_name, (ty, value) in TYPES.items():
        for writer, write in WRITERS.items():
            for reader, read in READERS.items():
                for suffix, bound, length in (("", "n <= 3", "n"), ("_fail", "n < 3", "n + 1")):
                    directory = out / f"{writer}_{reader}_{type_name}{suffix}"
                    directory.mkdir(parents=True, exist_ok=True)
                    text = CRATE.format(ty=ty,
                                        value=value,
                                        bound=bound,
                                        length=length,
                                        read=read,
                                        write=write.format(value=value))
                    # The value read is arbitrary, so nothing is claimed of it.
                    if suffix:
                        text = text.replace(f"x == {value}", "x == x")
                    (directory / "main.rs").write_text(text, encoding="utf-8")


main()
