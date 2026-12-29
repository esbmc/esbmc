fn inc(x: u8) -> u8 {
    x + 1
}

fn dbl(x: u8) -> u8 {
    x * 2
}

const T: [fn(u8) -> u8; 2] = [inc, dbl];

fn main() {
    let i = esbmc::any_usize();
    esbmc::assume(i < 2);
    // inc(3) is 4 and dbl(3) is 6.
    assert!(T[i](3) == 4);
}
