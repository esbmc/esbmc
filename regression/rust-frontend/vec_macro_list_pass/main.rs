fn main() {
    let a = vec![1u8, 2, 3];
    assert!(a.len() == 3);
    assert!(a[0] == 1 && a[1] == 2 && a[2] == 3);
    let b = vec![70_000u32, 5];
    assert!(b.len() == 2);
    assert!(b[0] == 70_000 && b[1] == 5);
    let c = vec![(1u8, 300u16), (2, 400)];
    assert!(c[0].1 == 300 && c[1].0 == 2 && c[1].1 == 400);
    let n = esbmc::any_u8();
    let d = vec![n, n.wrapping_add(1)];
    assert!(d[1] == d[0].wrapping_add(1));
    let e: Vec<i16> = vec![];
    assert!(e.is_empty());
}
