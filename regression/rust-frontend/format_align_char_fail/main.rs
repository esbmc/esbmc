fn main() {
    let c = esbmc::any_char();
    let s = format!("{c:2}");
    // The width counts characters, and `c` may have four bytes.
    assert!(s.len() < 5);
}
