// A zero-sized access through an aligned raw pointer is valid when dangling, one
// past the end or in a freed box and, for `read` and `write`, null (esbmc#13281).
use std::ptr::{self, NonNull};

#[derive(Clone, Copy)]
#[repr(align(4))]
struct Aligned;

fn main() {
    let null: *mut [u32; 0] = ptr::null_mut();
    let null_struct: *mut Aligned = ptr::null_mut();
    let mut a = [1u32, 2];
    let end = unsafe { a.as_mut_ptr().add(2) } as *mut [u32; 0];
    let dangling: NonNull<[u32; 0]> = NonNull::dangling();
    let freed = Box::into_raw(Box::new(7u32));
    drop(unsafe { Box::from_raw(freed) });
    let freed = freed as *mut [u32; 0];
    let mut z = [0u32; 0];
    unsafe {
        assert!(null.read().len() == 0);
        null.write([]);
        null_struct.write(Aligned);
        let _ = null_struct.read();
        end.write([]);
        assert!(end.read().len() == 0);
        ptr::swap(end, &raw mut z);
        ptr::swap(end, dangling.as_ptr());
        dangling.write([]);
        assert!(dangling.read().len() == 0);
        freed.write([]);
        assert!(freed.read().len() == 0);
    }
    assert!(a[0] == 1 && a[1] == 2);
}
