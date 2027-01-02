use std::rc::Rc;

fn main() {
    let a = Rc::new(esbmc::any_u8());
    std::mem::forget(a);
}
