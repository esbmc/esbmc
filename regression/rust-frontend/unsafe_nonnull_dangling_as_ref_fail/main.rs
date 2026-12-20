use std::ptr::NonNull;

fn main() {
    let d = NonNull::<u64>::dangling();
    let _r: &u64 = unsafe { d.as_ref() };
}
