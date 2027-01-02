fn add_one(x: u32) -> u32 {
    esbmc::requires(|| x < 100);
    esbmc::ensures(|result: &u32| *result == x + 1);
    if x == 99 { 0 } else { x + 1 }
}

fn main() {
    let x = esbmc::any_u32();
    add_one(x);
}
