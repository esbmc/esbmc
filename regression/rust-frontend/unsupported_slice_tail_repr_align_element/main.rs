use std::rc::Rc;

#[repr(align(64))]
#[derive(Clone, Copy)]
struct A(u8);

fn main() {
    let r: Rc<[A]> = Rc::new([A(1), A(2)]);
    assert!(r[1].0 == 2);
}
