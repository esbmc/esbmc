use std::rc::Rc;

fn main() {
    let a: Rc<[u8]> = Rc::new([1, 2, 3]);
    assert!(a[1] == 2);
}
