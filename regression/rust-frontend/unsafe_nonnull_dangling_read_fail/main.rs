use std::ptr::NonNull;

fn main() {
    let d = NonNull::<u32>::dangling();
    let _v = unsafe { d.read() };
}
