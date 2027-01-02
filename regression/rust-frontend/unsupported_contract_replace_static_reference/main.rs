use std::sync::atomic::{AtomicU32, Ordering::SeqCst};
static A: AtomicU32 = AtomicU32::new(0);
static R: &AtomicU32 = &A;
fn f(x: u32) -> u32 {
    esbmc::ensures(|r: &u32| *r == x);
    R.store(7, SeqCst);
    x
}
fn main() {
    f(1);
    assert!(A.load(SeqCst) == 0);
}
