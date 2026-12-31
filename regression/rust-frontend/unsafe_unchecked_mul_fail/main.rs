fn main() {
    let a = esbmc::any_i8();
    let b = esbmc::any_i8();
    esbmc::assume(a != 0 && a != -1);
    let _ = unsafe { a.unchecked_mul(b) };
}
