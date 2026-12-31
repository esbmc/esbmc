use core::ptr::NonNull;

fn main() {
    let d = NonNull::<u32>::dangling();
    unsafe { d.write_unaligned(1) };
}
