struct P {
    a: u8,
    b: u16,
}

fn main() {
    let mut x = esbmc::any_u8();
    let p = &raw const x;
    let m = &raw mut x;
    let y = unsafe { *p };
    assert!(y == x);
    unsafe { *m = y.wrapping_add(1) };
    assert!(x == y.wrapping_add(1));

    let mut a = [1u8, 2, 3];
    let q = &raw mut a[1];
    unsafe { *q = 9 };
    assert!(a == [1, 9, 3]);

    let mut s = P { a: 1, b: 2 };
    let r = &raw mut s;
    unsafe { (*r).b = 7 };
    let rb = unsafe { (*r).b };
    assert!(rb == 7 && s.a == 1);
}
