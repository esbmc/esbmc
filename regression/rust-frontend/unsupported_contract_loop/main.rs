fn f(x: u32) -> u32 {
    esbmc::requires(|| {
        let mut i = 0;
        while i < x {
            i += 1;
        }
        i == x
    });
    x
}
fn main() {
    f(1);
}
