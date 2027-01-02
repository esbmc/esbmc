fn even(x: u32) -> bool {
    esbmc::ensures(|r: &bool| *r == (x % 2 == 0));
    x % 2 == 0
}
fn main() {
    let y = 3;
    assert!(!even(unsafe { *(&raw const y) }));
}
