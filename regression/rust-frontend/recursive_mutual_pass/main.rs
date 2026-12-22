struct A {
    v: u8,
    b: Option<Box<B>>,
}
struct B {
    w: u16,
    a: Option<Box<A>>,
}

fn main() {
    let x = esbmc::any_u8();
    let inner = A { v: 7, b: None };
    let a = A { v: x, b: Some(Box::new(B { w: 300, a: Some(Box::new(inner)) })) };
    let b = a.b.as_ref().unwrap();
    assert!(b.w == 300 && b.a.as_ref().unwrap().v == 7 && a.v == x);
}
