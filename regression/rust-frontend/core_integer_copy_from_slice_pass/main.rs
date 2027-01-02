fn main() {
    let a = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    let mut b = [0u8; 3];
    let n = esbmc::any_usize();
    esbmc::assume(n <= 3);
    let s = &a[..n];
    let d = &mut b[..n];
    d.copy_from_slice(s);
    let mut i = 0;
    while i < 3 {
        if i < n {
            assert!(b[i] == a[i]);
        } else {
            assert!(b[i] == 0);
        }
        i += 1;
    }
}
