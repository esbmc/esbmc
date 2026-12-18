use std::mem::ManuallyDrop;
use std::ptr::{self, NonNull};

struct Guard<'a>(&'a mut u32);

impl Drop for Guard<'_> {
    fn drop(&mut self) {
        *self.0 += 1;
    }
}

fn main() {
    let mut a = [1u32, 2, 3];
    let i: usize = esbmc::any_usize();
    esbmc::assume(i < 3);
    let old = a[i];
    unsafe { ptr::drop_in_place(a.as_mut_ptr().add(i)) };
    assert!(a[i] == old);

    let mut b = 7u32;
    unsafe { NonNull::from(&mut b).drop_in_place() };
    assert!(b == 7);

    let mut count = 0u32;
    let mut guard = ManuallyDrop::new(Guard(&mut count));
    unsafe { ptr::drop_in_place(&mut *guard as *mut Guard) };
    assert!(count == 1);
}
