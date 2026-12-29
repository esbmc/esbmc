fn main() {
    let n = esbmc::any_u8();
    let mut v = Vec::with_capacity(4);
    v.push(n);
    v.push(2);
    let mut b = v.into_boxed_slice();
    b[1] = 3;
    assert!(b.len() == 2);
    assert!(b[0] == n && b[1] == 3);
}
