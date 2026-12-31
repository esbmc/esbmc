use std::rc::Rc;

#[repr(align(64))]
struct Wide<T: ?Sized>(T);

fn main() {
    let b: Box<Wide<[u8]>> = Box::new(Wide([1u8, 2]));
    let r: Rc<Wide<[u8]>> = Rc::from(b);
    assert!(r.0[1] == 2);
}
