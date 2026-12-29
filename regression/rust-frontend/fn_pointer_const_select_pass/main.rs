fn one(x: u8) -> u8 {
    x + 1
}

fn two(x: u8) -> u8 {
    x + 2
}

fn pick<T>() -> fn(u8) -> u8 {
    const { if core::mem::needs_drop::<T>() { one } else { two } }
}

fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x < 100);
    assert!(pick::<u8>()(x) == x + 2);
    assert!(pick::<Box<u8>>()(x) == x + 1);
}
