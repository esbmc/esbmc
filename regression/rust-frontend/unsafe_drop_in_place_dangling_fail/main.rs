use std::ptr::NonNull;

fn main() {
    let d = NonNull::<u32>::dangling();
    unsafe { d.drop_in_place() };
}
