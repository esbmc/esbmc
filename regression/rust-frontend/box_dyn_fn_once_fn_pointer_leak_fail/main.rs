fn keep(x: Box<u8>) -> u8 {
    *Box::leak(x)
}

fn main() {
    let x = esbmc::any_u8();
    let f: Box<dyn FnOnce(Box<u8>) -> u8> = Box::new(keep as fn(Box<u8>) -> u8);
    assert!(f(Box::new(x)) == x);
}
