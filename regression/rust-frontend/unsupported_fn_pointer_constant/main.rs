fn inc(x: u8) -> u8 {
    x + 1
}

const F: fn(u8) -> u8 = inc;

fn main() {
    assert!(F(1) == 2);
}
