fn main() {
    let a = [esbmc::any_u8(), 2, esbmc::any_u8()];
    let mut b = [1u8, 2, 3, 4];
    let p: *const [u8] = &a[..];
    let r = unsafe { p.as_ref().unwrap() };
    assert!(r.len() == 3 && r[1] == 2 && r[0] == a[0] && r[2] == a[2]);

    let m: *mut [u8] = &mut b[1..3];
    let w = unsafe { m.as_mut().unwrap() };
    w[1] = 9;
    assert!(w.len() == 2 && b[2] == 9 && b[1] == 2);

    let e: *const [u8] = &a[3..];
    assert!(unsafe { e.as_ref().unwrap() }.is_empty());
}
