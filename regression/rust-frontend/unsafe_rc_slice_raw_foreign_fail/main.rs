use std::rc::Rc;

fn main() {
    let x = [esbmc::any_u32(), 1];
    let p: *const [u32] = &x;
    let a = unsafe { Rc::from_raw(p) };
    assert!(a[1] == 1);
}
