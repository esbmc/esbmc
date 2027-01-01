fn returns() {}
static STOP: fn() -> ! = unsafe { std::mem::transmute(returns as fn()) };
fn main() {
    STOP();
}
