use std::ptr::NonNull;

fn main() {
    let z = NonNull::<()>::dangling();
    unsafe {
        z.write(());
        z.read();
    }
    let d = NonNull::<u32>::dangling();
    let e = unsafe { d.add(0) };
    assert!(d == e);
    assert!(d.as_ptr() == e.as_ptr());
}
