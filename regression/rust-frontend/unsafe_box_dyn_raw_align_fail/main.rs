// A box frees its memory with the layout of its contents.
use std::alloc::{alloc, Layout};

trait Value {
    fn get(&self) -> u64;
}
impl Value for u8 {
    fn get(&self) -> u64 {
        (*self).into()
    }
}
impl Value for u64 {
    fn get(&self) -> u64 {
        *self
    }
}

fn main() {
    unsafe {
        let p = alloc(Layout::from_size_align(8, 16).unwrap()) as *mut u64;
        p.write(9);
        let p: *mut dyn Value = p;
        let b = Box::from_raw(p);
        assert!(b.get() == 9);
    }
}
