use core::ptr::NonNull;

fn main() {
    let d = NonNull::<u32>::dangling();
    let _ = unsafe { d.read_unaligned() };
}
