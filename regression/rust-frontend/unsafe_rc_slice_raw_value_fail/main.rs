use std::rc::Rc;

fn main() {
    let x = esbmc::any_u16();
    let a: Rc<[u16]> = Rc::from([1, x].as_slice());
    let a = unsafe { Rc::from_raw(Rc::into_raw(a)) };
    assert!(a[1] != 7);
}
