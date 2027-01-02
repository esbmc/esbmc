fn id(x: u32) -> u32 {
    esbmc::ensures(|r: &u32| *r + 1 == x + 1);
    x
}
fn main() {
    id(esbmc::any_u32());
}
