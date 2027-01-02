// The coercion is in generic code: `Loud`'s `Drop` runs through the dyn
// value, and would be missed if the box were freed directly.
trait T {
    fn f(&self) -> u8;
}

struct Loud;

impl Drop for Loud {
    fn drop(&mut self) {
        panic!("dropped");
    }
}

impl T for Loud {
    fn f(&self) -> u8 {
        1
    }
}

fn boxed<X: T + 'static>(x: X) -> Box<dyn T> {
    Box::new(x)
}

fn main() {
    let b = boxed(Loud);
    assert!(b.f() == 1);
}
