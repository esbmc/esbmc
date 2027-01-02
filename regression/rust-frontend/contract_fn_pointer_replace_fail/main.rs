fn f(x: u32) -> u32 {
    esbmc::ensures(|r: &u32| *r >= x);
    x
}
fn main() {
    let p: fn(u32) -> u32 = f;
    assert!(p(3) == 3);
}
