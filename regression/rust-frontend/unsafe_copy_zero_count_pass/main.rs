// esbmc#13179: an empty copy needs aligned pointers, not valid ones.
use std::ptr::{self, NonNull};

#[repr(align(8))]
#[derive(Clone, Copy)]
struct Wide(u32);

fn main() {
    let mut a = [1u32, 2];
    let mut w = [Wide(1), Wide(2)];
    let p = a.as_mut_ptr();
    let end = unsafe { p.add(2) };
    let dangling: NonNull<u32> = NonNull::dangling();
    let k = esbmc::any_usize();
    esbmc::assume(k <= 2);
    unsafe {
        ptr::copy(end, p, 0);
        ptr::copy_nonoverlapping(p, p, 0);
        ptr::null::<u32>().copy_to(p, 0);
        ptr::copy_nonoverlapping(dangling.as_ptr(), end, 0);
        ptr::copy(p.byte_add(4 * k), p, 0);
        w.as_mut_ptr().add(2).copy_to(w.as_mut_ptr(), 0);
        ptr::copy((p as *const u8).add(1), p as *mut u8, 0);
    }
    assert!(a[0] == 1 && a[1] == 2);
    assert!(w[0].0 == 1);
}
