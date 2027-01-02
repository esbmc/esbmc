fn same(x: &u32) -> &u32 {
    esbmc::ensures(|r: &&u32| **r == *x);
    x
}
fn main() {
    same(&esbmc::any_u32());
}
