fn f(a: u32) -> u32 {
    esbmc::requires(|| a <= u32::MAX - 9);
    esbmc::ensures(|_: &u32| a.wrapping_add(10) - 5 > 0);
    a
}

fn main() {
    f(esbmc::any_u32());
}
