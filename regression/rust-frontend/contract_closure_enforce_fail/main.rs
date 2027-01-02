fn main() {
    let step = 3;
    let add = |x: u32| -> u32 {
        esbmc::requires(|| x < 10);
        esbmc::ensures(|r: &u32| *r < 12);
        x + step
    };
    add(esbmc::any_u32());
}
