// The size and offset are those of an `Rc<[u64]>` of one element, the alignment is not.
use std::alloc::{alloc, Layout};
use std::rc::Rc;

fn main() {
    unsafe {
        let p = alloc(Layout::from_size_align(24, 16).unwrap()) as *mut u64;
        p.write(1);
        p.add(1).write(1);
        p.add(2).write(9);
        let r = Rc::from_raw(std::ptr::slice_from_raw_parts(p.add(2), 1));
        assert!(r[0] == 9);
    }
}
