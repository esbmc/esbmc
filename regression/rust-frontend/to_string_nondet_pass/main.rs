fn main() {
    let n = esbmc::any_i8();
    let s = n.to_string();
    let b = s.as_bytes();
    assert!((b[0] == b'-') == (n < 0));
    assert!(b[b.len() - 1] == b'0' + (n % 10).unsigned_abs());
}
