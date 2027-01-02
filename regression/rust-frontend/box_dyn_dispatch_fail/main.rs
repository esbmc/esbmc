// Each box runs the method of the type it was made from: a dispatch that
// sent both boxes to one type's method would pass.
trait T {
    fn get(&self) -> u8;
}

struct A;

struct B(u8);

impl T for A {
    fn get(&self) -> u8 {
        1
    }
}

impl T for B {
    fn get(&self) -> u8 {
        self.0
    }
}

fn main() {
    let v = esbmc::any_u8();
    let a: Box<dyn T> = Box::new(A);
    let b: Box<dyn T> = Box::new(B(v));
    assert!(a.get() == b.get());
}
