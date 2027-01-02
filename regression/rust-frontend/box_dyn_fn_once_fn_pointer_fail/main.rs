fn inc(x: u8) -> u8 {
    x + 1
}

fn run(f: Box<dyn FnOnce(u8) -> u8>, x: u8) -> u8 {
    f(x)
}

fn main() {
    let x = esbmc::any_u8();
    assert!(run(Box::new(inc as fn(u8) -> u8), x) > x);
}
