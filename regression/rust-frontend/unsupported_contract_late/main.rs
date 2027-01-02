fn f(x: u8) -> u8 {
    let y = x / 2 + g();
    esbmc::ensures(|r: &u8| *r == y);
    y
}
fn g() -> u8 {
    1
}
fn main() {
    f(1);
}
