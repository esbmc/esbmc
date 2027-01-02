fn add_one(x: u32) -> u32 {
    esbmc::requires(|| x < 100);
    esbmc::ensures(|result: &u32| *result == x + 1);
    x + 1
}

fn main() {
    let x = esbmc::any_u32();
    esbmc::assume(x < 100);
    assert!(add_one(x) == x + 1);
}
