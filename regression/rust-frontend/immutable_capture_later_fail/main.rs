fn main() {
    let x = 5u32;
    let mut n = 0u32;
    let mut f = move || { n += 1; (&raw const x, x + n) };
    let (p, a) = f();
    assert!(a == 6);
    unsafe { *(p as *mut u32) = 7 };
    let (_, b) = f();
    assert!(b == 9);
}
