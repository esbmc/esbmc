fn main() {
    let mut a = [true, false, true];
    let (i, j, x) = (esbmc::any_usize(), esbmc::any_usize(), esbmc::any_u8());
    esbmc::assume(i < 3 && j < 3);
    esbmc::assume(x <= 1);
    unsafe { *(&raw mut a[i] as *mut u8) = x };
    let c = a[j];
    assert!(i != j || c == (x == 1));
}
