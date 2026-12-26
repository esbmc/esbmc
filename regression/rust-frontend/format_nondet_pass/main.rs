fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n > 96);
    let s = format!("n={}", n);
    let b = s.as_bytes();
    assert!(b[0] == b'n' && b[1] == b'=');
    assert!(b.len() == if n > 99 { 5 } else { 4 });
    assert!(b[b.len() - 1] == b'0' + n % 10);
}
