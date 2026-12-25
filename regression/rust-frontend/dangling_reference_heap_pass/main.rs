fn main() {
    let v = vec![(1u8, 2u32), (3, 4)];
    let b = Box::new([5u64, 6]);
    let slots = (&v[1], &b[1], &v[..]);
    let p = &raw const slots;
    let (x, y, s) = unsafe { p.read() };
    assert!(x.1 == 4 && *y == 6 && s[0].0 == 1);
}
