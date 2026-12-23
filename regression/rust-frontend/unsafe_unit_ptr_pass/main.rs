// An access of size zero is valid at every address: past the end of an
// allocation, at a dangling pointer and, for `read` and `write`, at null.
use std::ptr::{self, NonNull};

fn main() {
    let mut a = [(); 2];
    let end = unsafe { a.as_mut_ptr().add(2) };
    let dangling: NonNull<()> = NonNull::dangling();
    let null: *mut () = ptr::null_mut();
    unsafe {
        end.write(());
        assert!(*end == ());
        *end = ();
        dangling.write(());
        assert!(*dangling.as_ref() == ());
        null.write(());
        assert!(null.read() == ());
    }
}
