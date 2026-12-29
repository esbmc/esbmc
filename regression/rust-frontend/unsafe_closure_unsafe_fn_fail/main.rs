// The body of an `unsafe fn` is unsafe context for its closures too.
unsafe fn head(p: *const u8, len: usize) -> &'static [u8] {
    let make = |n: usize| std::slice::from_raw_parts(p, n);
    make(len)
}

fn main() {
    let a = [1u8, 2];
    let n = esbmc::any_usize();
    esbmc::assume(n <= 3);
    let s = unsafe { head(a.as_ptr(), n) };
    assert!(s.len() == n);
}
