use std::sync::atomic::AtomicU32;
struct State {
    calls: AtomicU32,
    limit: u32,
}
static STATE: State = State { calls: AtomicU32::new(0), limit: 10 };
fn f(x: u32) -> u32 {
    esbmc::requires(|| x < STATE.limit);
    x
}
fn main() {
    f(1);
    assert!(STATE.calls.load(std::sync::atomic::Ordering::SeqCst) == 0);
}
