fn main() {
    let a = [1u32, 2, 3, 4];
    let i = esbmc::any_usize();
    let j = esbmc::any_usize();
    esbmc::assume(i < 4 && j < 4);
    let p = &a[i] as *const u32;
    let q = &a[j] as *const u32;
    assert!((p == q) == (i == j));
    assert!((p < q) == (i < j));
    assert!((p >= q) == (i >= j));
    let x = 5u8;
    let y = 6u8;
    assert!(&x as *const u8 != &y as *const u8);
    let mut z = 0u16;
    let r = &raw mut z;
    assert!(r == &raw const z as *mut u16);
}
