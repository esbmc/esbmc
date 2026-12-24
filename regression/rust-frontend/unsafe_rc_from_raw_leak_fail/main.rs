use std::rc::Rc;

fn main() {
    let a = Rc::new(esbmc::any_u8());
    let p = Rc::into_raw(a);
    let a = unsafe { Rc::from_raw(p) };
    std::mem::forget(a);
}
