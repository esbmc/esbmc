use std::rc::Rc;

fn main() {
    let r = Rc::new(5u8);
    let v = vec![r.clone(), r.clone()];
    assert!(Rc::strong_count(&r) == 3);
    drop(v);
    assert!(Rc::strong_count(&r) == 1);
}
