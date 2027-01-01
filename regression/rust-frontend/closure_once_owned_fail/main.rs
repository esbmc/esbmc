fn run<F: FnOnce(u8) -> u8>(f: F) -> u8 {
    f(1)
}
fn main() {
    let b = Box::new(esbmc::any_u8());
    let g = move |x| *b + x;
    run(g);
}
