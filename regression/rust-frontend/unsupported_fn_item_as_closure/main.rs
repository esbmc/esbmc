fn inc(x: u8) -> u8 {
    x + 1
}

fn apply<F: Fn(u8) -> u8>(f: F, x: u8) -> u8 {
    f(x)
}

fn main() {
    assert!(apply(inc, 1) == 2);
}
