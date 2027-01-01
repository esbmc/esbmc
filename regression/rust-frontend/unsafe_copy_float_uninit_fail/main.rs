use std::alloc::{alloc, dealloc, Layout};
use std::ptr;

fn main() {
    let mut b = [0.0f32; 2];
    unsafe {
        let layout = Layout::array::<f32>(2).unwrap();
        let p = alloc(layout) as *mut f32;
        p.write(1.0);
        ptr::copy_nonoverlapping(p, b.as_mut_ptr(), 2);
        dealloc(p as *mut u8, layout);
    }
    assert!(b[0] == 1.0 && (b[1] < 2.0 || !(b[1] < 2.0)));
}
