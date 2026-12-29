struct Name {
    first: u8,
    rest: str,
}

fn name(s: &str) -> &Name {
    let p = std::ptr::slice_from_raw_parts(s.as_ptr(), s.len() - 1);
    unsafe { &*(p as *const Name) }
}

fn main() {
    let n = name(if esbmc::any_bool() { "abc" } else { "xyz!" });
    assert!(n.first == b'a' || n.first == b'x');
    assert!(n.rest.len() == if n.first == b'a' { 2 } else { 3 });
    assert!(n.rest.as_bytes()[0] == n.first + 1);
}
