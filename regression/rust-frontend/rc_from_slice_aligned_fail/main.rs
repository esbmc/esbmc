use std::rc::Rc;

#[derive(Clone, Copy)]
#[repr(align(16))]
struct Wide(u8);

fn main() {
    let x = esbmc::any_u8();
    let r: Rc<[Wide]> = Rc::from(&[Wide(x), Wide(2)][..]);
    assert!(r.as_ptr() as usize % 16 == 0);
    assert!(r[1].0 == 2 && r[0].0 != x);
}
