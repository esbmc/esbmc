fn digit(x: u32) -> (u32, char) {
    esbmc::ensures(|r: &(u32, char)| r.0 == x);
    (x, '0')
}
fn main() {
    digit(esbmc::any_u32());
}
