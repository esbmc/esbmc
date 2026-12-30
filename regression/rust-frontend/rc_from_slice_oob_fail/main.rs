use std::rc::Rc;

fn main() {
    let r: Rc<[u16]> = Rc::from(&[1u16, 2][..]);
    let p = r.as_ptr();
    let i = esbmc::any_usize();
    esbmc::assume(i <= 2);
    assert!(unsafe { *p.wrapping_add(i) } as usize == i + 1);
}
