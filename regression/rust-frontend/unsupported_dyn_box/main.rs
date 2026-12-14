trait T {
    fn f(&self) -> u8;
}

struct S;

impl T for S {
    fn f(&self) -> u8 {
        1
    }
}

fn main() {
    let b: Box<dyn T> = Box::new(S);
    assert!(b.f() == 1);
}
