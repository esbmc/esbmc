struct P {
    a: u8,
    b: u8,
}

fn main() {
    let x = esbmc::any_u8();
    let p = P { a: x, b: 1 };
    let f: Box<dyn FnOnce() -> P> = Box::new(move || p);
    let q = f();
    assert!(q.a == x && q.b == 1);
}
