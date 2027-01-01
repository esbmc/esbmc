// `unsafe` code turns on the check that immutable captures are not written. The
// destructor may write them.
struct Wipe(Box<u8>, u8);
impl Drop for Wipe {
    fn drop(&mut self) {
        *self.0 = 0;
        self.1 = 0;
    }
}
fn run<F: FnOnce() -> u8>(f: F) -> u8 {
    f()
}
fn main() {
    let n = esbmc::any_u8();
    let w = Wipe(Box::new(n), 1);
    let g = move || {
        let w = &w;
        let p = &raw const w.1;
        *w.0 ^ unsafe { *p }
    };
    assert!(run(g) == n ^ 1);
}
