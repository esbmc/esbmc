use std::mem::MaybeUninit;
fn main() {
    let mut a: MaybeUninit<u32> = MaybeUninit::new(1);
    let mut i = 0usize;
    esbmc::loop_invariant(|| i <= 1);
    while i < 1 { a = MaybeUninit::uninit(); i += 1; }
    let v = unsafe { a.assume_init() };
    assert!(v == v);
}
