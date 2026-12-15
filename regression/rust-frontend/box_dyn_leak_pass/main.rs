// Every `Box<dyn T>` is freed when it is dropped, moved into a call or
// replaced.
trait T {
    fn f(&self) -> u8;
}

struct A(u8);

struct Z;

impl T for A {
    fn f(&self) -> u8 {
        self.0
    }
}

impl T for Z {
    fn f(&self) -> u8 {
        0
    }
}

fn take(b: Box<dyn T>) -> u8 {
    b.f()
}

fn main() {
    let v = esbmc::any_u8();
    let mut b: Box<dyn T> = Box::new(A(v));
    assert!(b.f() == v);
    b = Box::new(Z);
    assert!(take(b) == 0);
    let c: Box<dyn T> = if esbmc::any_bool() { Box::new(A(1)) } else { Box::new(Z) };
    assert!(c.f() <= 1);
}
