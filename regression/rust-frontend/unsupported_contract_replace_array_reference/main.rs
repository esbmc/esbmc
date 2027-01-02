fn one(x: &u32) -> [&u32; 1] {
    esbmc::ensures(|r: &[&u32; 1]| *r[0] == *x);
    [x]
}
fn main() {
    one(&esbmc::any_u32());
}
