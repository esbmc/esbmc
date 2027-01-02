use std::time::Duration;

union Bits {
    time: Duration,
    words: [u32; 4],
}

fn main() {
    let n = esbmc::any_u32();
    esbmc::assume(n <= 1_000_000_000);
    let b = Bits { words: [n; 4] };
    let time = unsafe { b.time };
    assert!(time.subsec_nanos() == n);
}
