fn zero(_: u8) -> u8 {
    0
}

fn same(x: u8) -> u8 {
    x
}

fn half(x: u8) -> u8 {
    x / 2
}

fn main() {
    let table: [fn(u8) -> u8; 3] = [same, half, zero];
    let i = esbmc::any_usize();
    esbmc::assume(i < 3);
    let x = esbmc::any_u8();
    esbmc::assume(x > 0);
    // Holds for same and half; zero is the last entry.
    assert!(table[i](x) > 0 || x == 1);
}
