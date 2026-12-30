fn main() {
    let dash = esbmc::any_bool();
    let s = if dash {
        "a-b".replace("-", "::")
    } else {
        "axb".replace("-", "::")
    };
    assert!(s.len() == if dash { 4 } else { 3 });
    assert!(s.as_bytes()[1] == if dash { b':' } else { b'x' });
}
