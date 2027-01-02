fn pair(x: u8) -> (u8, bool) {
    esbmc::ensures(|r: &(u8, bool)| r.0 == x);
    (x, true)
}
fn main() {
    pair(1);
}
