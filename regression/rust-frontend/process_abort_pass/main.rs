fn half(x: u8) -> u8 {
    if x % 2 == 1 {
        std::process::abort();
    }
    x / 2
}

fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x % 2 == 0);
    assert!(half(x) < 128);
}
