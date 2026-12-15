fn main() {
    let a = [esbmc::any_u8(), esbmc::any_u8()];
    let mut k = 0u32;
    for (i, v) in a.iter().enumerate() {
        k += (i as u32 + 1) * *v as u32;
    }
    assert!(k == a[0] as u32 + 2 * a[1] as u32);
    let n = esbmc::any_u8();
    esbmc::assume(n <= 4);
    let mut m = 0u8;
    for (i, v) in (0..n).enumerate() {
        assert!(i as u8 == v);
        m += 1;
    }
    assert!(m == n);
}
