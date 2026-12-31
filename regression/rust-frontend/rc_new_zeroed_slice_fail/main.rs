use std::rc::Rc;

fn main() {
    let r = Rc::<[u16]>::new_zeroed_slice(3);
    let r = unsafe { r.assume_init() };
    let i = esbmc::any_usize();
    esbmc::assume(i < 3);
    assert!(r.len() == 3 && r[i] != 0);
}
