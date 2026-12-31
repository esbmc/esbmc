fn yes() -> bool { true }
fn main() {
    let mut i = 0u32;
    esbmc::loop_invariant(yes);
    while i < 3 { i += 1; }
}
