fn main() {
    let n = esbmc::any_u8();
    let a = Box::<[u8]>::from(vec![n, 2]);
    let mut b = a.clone();
    b[0] = 9;
    let mut c = vec![0u8].into_boxed_slice();
    c.clone_from(&b);
    assert!(c.len() == 2 && c[0] == 9);
    assert!(b[0] == 9 && b[1] == 2);
    assert!(a[0] == n);
}
