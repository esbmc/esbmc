fn main() {
    let n = esbmc::any_usize();
    esbmc::assume(n <= 1000);
    let b = unsafe { Box::from_raw(Box::into_raw(vec![0u32; n].into_boxed_slice())) };
    assert!(b.len() == n);
}
