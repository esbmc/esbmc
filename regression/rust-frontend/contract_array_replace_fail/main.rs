fn pair(a: u32, b: u32) -> [u32; 2] {
    esbmc::ensures(|r: &[u32; 2]| r[0] == a);
    [a, b]
}
fn main() {
    let (a, b) = (esbmc::any_u32(), esbmc::any_u32());
    let r = pair(a, b);
    assert!(r[0] == a && r[1] == b);
}
// esbmc-oracle: abstracted: the contract admits what the body does not do.
