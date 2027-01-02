// The destructor of an upcast box is the concrete type's.
trait Base {}
trait Sub: Base {}

struct A(u8);

impl Base for A {}
impl Sub for A {}
impl Drop for A {
    fn drop(&mut self) {
        assert!(self.0 != 200, "upcast drop");
    }
}

fn main() {
    let s: Box<dyn Sub> = Box::new(A(esbmc::any_u8()));
    let _b: Box<dyn Base> = s;
}
