use std::rc::Rc;

fn main() {
    let p = Rc::into_raw(Rc::new([1u32, 2])) as *const u32;
    let x = unsafe { *p.add(1) };
    assert!(x == 2);
}
