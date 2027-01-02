fn sum(n: u32) -> u32 {
    esbmc::requires(|| n <= 1000);
    esbmc::ensures(|r: &u32| *r == n * (n + 1) / 2);
    if n == 0 { 0 } else { n + sum(n - 1) }
}

fn main() {
    let n = esbmc::any_u32();
    esbmc::assume(n <= 1000);
    sum(n);
}
