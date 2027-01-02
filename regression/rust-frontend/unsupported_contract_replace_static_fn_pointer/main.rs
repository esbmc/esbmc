use std::sync::atomic::{AtomicU32, Ordering::SeqCst};
static CALLS: AtomicU32 = AtomicU32::new(0);
fn f(x: u32) -> u32 {
    esbmc::ensures(|r: &u32| *r == x);
    let count: fn() = g;
    count();
    x
}
fn g() {
    CALLS.fetch_add(1, SeqCst);
}
fn main() {
    f(1);
    assert!(CALLS.load(SeqCst) == 0);
}
