fn f(x: u32) -> u32 {
    esbmc::ensures(|r: &u32| {
        let mut y = 1;
        let p = &raw const y;
        y = *r;
        unsafe { *p == y - y + 1 }
    });
    x
}
fn main() {
    f(5);
}
