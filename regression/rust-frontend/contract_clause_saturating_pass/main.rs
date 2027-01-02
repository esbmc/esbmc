fn f(a: u32) -> u32 {
    esbmc::requires(|| a >= u32::MAX - 20 && a < u32::MAX - 9);
    esbmc::ensures(|_: &u32| a.wrapping_add(10).saturating_sub(5) != 0);
    esbmc::ensures(|r: &u32| *r + 0 == *r && a * 1 == a && a - a == 0);
    esbmc::ensures(|_: &u32| { let mut i = 0; while i < 5 { i += 1; } i == 5 });
    a
}

fn main() {
    f(esbmc::any_u32());
}
