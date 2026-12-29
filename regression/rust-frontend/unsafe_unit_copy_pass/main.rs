// esbmc#12914: a copy of zero-sized elements accesses no memory, so any
// pointer and any count will do.
use std::ptr::{self, NonNull};

fn main() {
    let mut a = [(); 2];
    let start = a.as_mut_ptr();
    let end = unsafe { start.add(2) };
    let dangling: NonNull<()> = NonNull::dangling();
    let null: *mut () = ptr::null_mut();
    let n = esbmc::any_usize();
    unsafe {
        ptr::copy_nonoverlapping(end, dangling.as_ptr(), n);
        ptr::copy_nonoverlapping(start, start, n);
        ptr::copy(start, end, n);
        ptr::copy(null, end, n);
        null.copy_to(start, n);
        end.copy_from_nonoverlapping(null, n);
        dangling.copy_to(dangling, n);
    }
    assert!(a[1] == ());
}
