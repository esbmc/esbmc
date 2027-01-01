fn add_one(x: u32) -> u32 {
    x + 1
}
fn choose(x: u32) -> fn(u32) -> u32 {
    esbmc::ensures(|_: &fn(u32) -> u32| true);
    add_one
}
fn main() {
    choose(esbmc::any_u32());
}
