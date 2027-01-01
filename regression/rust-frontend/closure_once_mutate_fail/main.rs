struct Count(u8);
impl Drop for Count {
    fn drop(&mut self) {
        assert!(self.0 < 9);
    }
}
fn run<F: FnOnce(u8)>(f: F) {
    f(5)
}
fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n < 5);
    let mut count = Count(n);
    let g = move |x| {
        let count = &mut count;
        count.0 += x;
    };
    run(g);
}
