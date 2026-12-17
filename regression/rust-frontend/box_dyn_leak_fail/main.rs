// `mem::forget` skips the drop, so the boxed object leaks.
trait T {
    fn f(&self) -> u8;
}

struct A(u8);

impl T for A {
    fn f(&self) -> u8 {
        self.0
    }
}

fn main() {
    let b: Box<dyn T> = Box::new(A(esbmc::any_u8()));
    std::mem::forget(b);
}
