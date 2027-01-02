fn even(x: u32) -> bool {
    esbmc::requires(|| x < 100);
    x % 2 == 0
}

fn main() {
    let x = esbmc::any_u32();
    esbmc::assume(x < 100);
    let b = even(x);
    let byte = unsafe { *(&b as *const bool as *const u8) };
    assert!(byte <= 1);
}
