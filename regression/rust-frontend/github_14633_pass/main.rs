use std::ptr;

fn main() {
    let mut a = [1.0f32, 2.0, 3.0, 4.0];
    let mut b = [0u32; 4];
    let c = esbmc::any_bool();
    unsafe {
        let to = if c { a.as_mut_ptr().add(1) } else { b.as_mut_ptr() as *mut f32 };
        ptr::copy(a.as_ptr(), to, 3);
    }
    assert!(!c || (a[1] == 1.0 && a[2] == 2.0 && a[3] == 3.0));
}
