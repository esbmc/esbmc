use std::rc::Rc;

fn main() {
    let a: Rc<[u8]> = Rc::from([1u8, 2].as_slice());
    assert!(a[1] == 2);
}
