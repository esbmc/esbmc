fn f(x: u32) -> u32 {
    esbmc::ensures(|r: &u32| char::from_u32(*r).is_some());
    x
}
fn main() {
    f(65);
}
