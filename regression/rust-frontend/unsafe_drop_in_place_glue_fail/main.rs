use std::mem::ManuallyDrop;
use std::ptr;

struct Guard<'a>(&'a mut u32);

impl Drop for Guard<'_> {
    fn drop(&mut self) {
        *self.0 += 1;
    }
}

fn main() {
    let mut count = 0u32;
    let mut guard = ManuallyDrop::new(Guard(&mut count));
    unsafe { ptr::drop_in_place(&mut *guard as *mut Guard) };
    assert!(count == 0);
}
