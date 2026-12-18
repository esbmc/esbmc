fn add(a: u8, b: u8) -> u8 {
    a.wrapping_add(b)
}

fn max(a: u8, b: u8) -> u8 {
    if a > b {
        a
    } else {
        b
    }
}

fn run(f: fn(u8, u8) -> u8, a: u8, b: u8) -> u8 {
    f(a, b)
}

fn main() {
    let x = esbmc::any_u8();
    let f: fn(u8, u8) -> u8 = if esbmc::any_bool() { max } else { add };
    // Holds for max, and fails for add when x + 1 wraps to 0.
    assert!(run(f, x, 1) >= x);
}
