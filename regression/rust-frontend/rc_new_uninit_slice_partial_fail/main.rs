use std::rc::Rc;

fn main() {
    let x = esbmc::any_u16();
    let mut r = Rc::<[u16]>::new_uninit_slice(2);
    let s = Rc::get_mut(&mut r).unwrap();
    s[0].write(x);
    let r = unsafe { r.assume_init() };
    assert!(r.len() == 2 && r[0] == x);
}
