// The box is freed when the call returns, so `p` dangles.
fn run<F: FnOnce() -> *const u8>(f: F) -> *const u8 {
    f()
}
fn main() {
    let b = Box::new(esbmc::any_u8());
    let g = move || &raw const *b;
    let p = run(g);
    let _n = unsafe { *p };
}
