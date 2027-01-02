// `mem::forget` of an upcast Box leaks the boxed object.
trait Base {
    fn f(&self) -> u8;
}

trait Sub: Base {}

struct A(u8);

impl Base for A {
    fn f(&self) -> u8 {
        self.0
    }
}

impl Sub for A {}

fn main() {
    let s: Box<dyn Sub> = Box::new(A(esbmc::any_u8()));
    let b: Box<dyn Base> = s;
    std::mem::forget(b);
}
