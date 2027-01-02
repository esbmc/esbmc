fn half(x: u32) -> Option<u32> {
    esbmc::ensures(|r: &Option<u32>| r.is_some() == (x % 2 == 0));
    if x % 2 == 0 { Some(x / 2) } else { None }
}
fn main() {
    half(esbmc::any_u32());
}
