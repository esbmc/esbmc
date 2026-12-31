// Undefined behaviour: `q` is null, not a pointer from `Rc::into_raw`.
use std::rc::Rc;

fn main() {
    let r = Rc::into_raw(Rc::new(5u32));
    let q = r.wrapping_sub(r.addr() / 4);
    unsafe { Rc::increment_strong_count(q) };
}
