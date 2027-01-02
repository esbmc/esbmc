#!/usr/bin/env python3
"""Write the Challenge 4 (`btree::node`) harness crates for the native Rust
frontend, one directory per harness, each with a main.rs.

A harness builds a `BTreeMap<u8, V>` (`V` is `u8` and `u32`) with concrete keys
and values that depend on a nondeterministic one, calls the public method that
runs the functions the challenge lists, and states the result in safe Rust. The
`*_pointers` ones compare two maps of raw pointers instead. The module is
private, so its functions are not called one by one. alloc's own MIR runs;
nothing is copied. The challenge asks for loops of any length and a generic `K`
and `V`; every crate here is bounded and monomorphic, so no result solves it.
The harnesses are not Kani's: "expected" is the verdict the documentation gives.
A directory name ending in `_fail` states a wrong property and must read FAILED.

usage: ch4_harnesses.py <output directory>
"""
import sys
from pathlib import Path

CRATES = {}


def pair(name, setup, good, bad):
    """Add a crate that asserts `good` after `setup`, and a `_fail` one that asserts `bad`."""
    for suffix, check in (("", good), ("_fail", bad)):
        CRATES[name + suffix] = ("use std::collections::BTreeMap;\n\nfn main() {\n" + setup +
                                 f"    assert!({check});\n}}\n")


def tree(value, keys, name="m"):
    return (f"    let mut {name} = BTreeMap::new();\n"
            f"    for k in {keys} {{\n        {name}.insert(k, x ^ k as {value});\n    }}\n")


for V in ("u8", "u32"):
    X = f"    let x = esbmc::any_{V}();\n"
    # A leaf holds 11 keys: these are one leaf, and two below a root.
    LEAF = X + tree(V, "0..4u8")
    TWO = X + tree(V, "0..12u8")
    COUNT = "    let mut n = 0;\n"

    # LeafNode::new, NodeRef::push, first_kv, last_kv
    pair(f"leaf_ends_{V}", LEAF,
         "m.first_key_value() == Some((&0, &x)) && m.last_key_value() == Some((&3, &(x ^ 3)))",
         "m.last_key_value() == Some((&3, &x))")
    # Handle::insert_recursing, NodeRef::new_internal
    pair(f"split_ascending_{V}", TWO, "m.len() == 12 && m[&0] == x && m[&11] == x ^ 11",
         "m[&11] == x")
    pair(f"split_descending_{V}", X + tree(V, "(0..12u8).rev()"),
         "m.len() == 12 && m[&0] == x && m[&11] == x ^ 11", "m[&11] == x")
    # Handle::into_val_mut, into_kv_valmut
    pair(f"get_mut_{V}", TWO + "    *m.get_mut(&9).unwrap() = 1;\n", "m[&9] == 1 && m[&8] == x ^ 8",
         "m[&9] == x ^ 9")
    pair(f"entry_{V}", TWO + "    *m.entry(5).or_insert(0) = 1;\n    m.entry(20).or_insert(2);\n",
         "m[&5] == 1 && m[&20] == 2 && m.len() == 13", "m.len() == 12")
    # NodeRef::first_edge, last_edge, ascend, Handle::descend, right_kv, left_kv
    pair(
        f"iter_{V}", TWO + COUNT + "    for (k, v) in &m {\n        assert!(*k == n && *v == x ^ " +
        f"n as {V});\n" + "        n += 1;\n    }\n", "n == 12", "n == 11")
    pair(f"iter_back_{V}", TWO + "    let mut i = m.iter();\n    i.next_back();\n",
         "i.next_back() == Some((&10, &(x ^ 10))) && i.len() == 10",
         "i.next_back() == Some((&11, &(x ^ 11)))")
    pair(f"values_mut_{V}", TWO + "    for v in m.values_mut() {\n        *v ^= x;\n    }\n",
         "m[&0] == 0 && m[&6] == 6 && m[&11] == 11", "m[&6] == x ^ 6")
    # NodeRef::as_leaf_dying, into_leaf, deallocate
    pair(
        f"into_iter_{V}", TWO + COUNT + "    for (k, _) in m {\n        assert!(k == n);\n" +
        "        n += 1;\n    }\n", "n == 12", "n == 13")
    pair(f"into_iter_partial_{V}", TWO + "    let mut i = m.into_iter();\n    i.next();\n",
         "i.next_back() == Some((11, x ^ 11)) && i.len() == 10", "i.len() == 12")
    # BalancingContext::do_merge, NodeRef::pop_internal_level
    pair(f"merge_{V}", TWO + "    m.remove(&11);\n    let v = m.remove(&10);\n",
         "v == Some(x ^ 10) && m.len() == 10 && m[&9] == x ^ 9 && m[&0] == x", "v == Some(x)")
    # BalancingContext::steal_right and steal_left
    pair(f"steal_right_{V}", X + tree(V, "0..15u8") + "    m.remove(&0);\n    m.remove(&1);\n",
         "m.len() == 13 && m[&2] == x ^ 2 && m[&6] == x ^ 6 && m[&14] == x ^ 14", "m[&6] == x")
    pair(f"steal_left_{V}",
         X + tree(V, "(0..15u8).rev()") + "    m.remove(&14);\n    m.remove(&13);\n",
         "m.len() == 13 && m[&12] == x ^ 12 && m[&8] == x ^ 8 && m[&0] == x", "m[&8] == x")
    pair(f"remove_internal_{V}", TWO + "    let v = m.remove(&6);\n",
         "v == Some(x ^ 6) && m.len() == 11 && !m.contains_key(&6) && m[&7] == x ^ 7",
         "m.contains_key(&6)")
    pair(f"pop_{V}", TWO + "    let a = m.pop_first();\n    let b = m.pop_last();\n",
         "a == Some((0, x)) && b == Some((11, x ^ 11)) && m.len() == 10", "m.len() == 11")
    # bulk_steal_left, from append and split_off
    pair(f"append_{V}", TWO + tree(V, "12..16u8", "o") + "    m.append(&mut o);\n",
         "o.is_empty() && m.len() == 16 && m[&3] == x ^ 3 && m[&15] == x ^ 15", "m.len() == 12")
    pair(f"split_off_{V}", TWO + "    let o = m.split_off(&4);\n",
         "m.len() == 4 && o.len() == 8 && m[&3] == x ^ 3 && o[&4] == x ^ 4", "m.contains_key(&4)")
    pair(f"retain_{V}", TWO + "    m.retain(|k, _| k % 2 == 0);\n",
         "m.len() == 6 && m[&10] == x ^ 10 && !m.contains_key(&5)", "m.len() == 7")
    pair(f"clone_{V}", TWO + "    let c = m.clone();\n    m.insert(3, 0);\n",
         "c.len() == 12 && c[&3] == x ^ 3 && m[&3] == 0", "c[&3] == 0")
    # LeafRange: Handle::eq, whose two nodes differ until the last leaf
    pair(f"range_leaf_{V}", LEAF + "    let mut r = m.range(1..3);\n",
         "r.next() == Some((&1, &(x ^ 1))) && r.next().is_some() && r.next().is_none()",
         "r.next() == Some((&0, &x))")
    pair(f"range_next_{V}", TWO + "    let mut r = m.range(5..8);\n    r.next();\n    r.next();\n",
         "r.next() == Some((&7, &(x ^ 7))) && r.next().is_none()", "r.next().is_none()")
    pair(f"range_next_back_{V}", TWO + "    let mut r = m.range(5..=7);\n",
         "r.next_back() == Some((&7, &(x ^ 7))) && r.next_back() == Some((&6, &(x ^ 6)))",
         "r.next_back() == Some((&8, &(x ^ 8)))")
    pair(
        f"range_all_{V}", TWO + COUNT + "    for (k, _) in m.range(..) {\n" +
        "        assert!(*k == n);\n        n += 1;\n    }\n", "n == 12", "n == 11")
    pair(f"range_mut_{V}", TWO + "    for (_, v) in m.range_mut(4..9) {\n        *v = 0;\n    }\n",
         "m[&3] == x ^ 3 && m[&4] == 0 && m[&6] == 0 && m[&8] == 0 && m[&9] == x ^ 9",
         "m[&8] == x ^ 8")
    pair(f"range_three_leaves_{V}",
         X + tree(V, "0..19u8") + COUNT + "    for _ in m.range(2..17) {\n        n += 1;\n    }\n",
         "n == 15", "n == 14")

# NodeRef::first_edge, Handle::next_leaf_edge, for two maps of raw pointers
POINTERS = ("    let (a, b) = ([1u8; 12], 1u8);\n"
            "    let mut m = BTreeMap::new();\n    let mut o = BTreeMap::new();\n"
            "    for k in 0..12u8 {\n        m.insert(k, &raw const a[k as usize]);\n"
            "        o.insert(k, &raw const a[k as usize]);\n    }\n")
pair("eq_pointers", POINTERS, "m == o && m[&0] != &raw const b", "m != o")
pair("ne_pointers", POINTERS + "    o.insert(11, &raw const b);\n", "m != o", "m == o")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    for crate, source in CRATES.items():
        directory = Path(sys.argv[1]) / crate
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "main.rs").write_text(source)
    print(f"{len(CRATES)} crates")
