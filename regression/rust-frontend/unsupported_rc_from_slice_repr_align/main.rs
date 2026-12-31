use std::rc::Rc;

#[derive(Clone, Copy)]
#[repr(align(32))]
struct Wide(u8);

fn main() {
    let r: Rc<[Wide]> = Rc::from(&[Wide(1), Wide(2)][..]);
    assert!(r[1].0 == 2);
}
