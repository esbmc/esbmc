fn main() {
    let a = esbmc::any_i64();
    esbmc::assume(a == i64::MIN);
    let _ = unsafe { a.unchecked_neg() };
}
