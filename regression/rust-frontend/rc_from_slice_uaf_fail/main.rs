use std::rc::Rc;

fn main() {
    let r: Rc<[u16]> = Rc::from(&[1u16, 2][..]);
    let p = r.as_ptr();
    assert!(unsafe { *p } == 1);
    drop(r);
    let _x = unsafe { *p };
}
