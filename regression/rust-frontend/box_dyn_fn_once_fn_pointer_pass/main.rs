fn inc(x: Box<u8>) -> u8 {
    x.wrapping_add(1)
}

fn run(f: Box<dyn FnOnce(Box<u8>) -> u8>, x: u8) -> u8 {
    f(Box::new(x))
}

fn main() {
    let x = esbmc::any_u8();
    assert!(run(Box::new(inc as fn(Box<u8>) -> u8), x) == x.wrapping_add(1));
    let unused: Box<dyn FnOnce(Box<u8>) -> u8> = Box::new(inc as fn(Box<u8>) -> u8);
    drop(unused);
}
