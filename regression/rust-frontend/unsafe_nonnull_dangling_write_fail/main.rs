use std::ptr::NonNull;

fn main() {
    let d = NonNull::<u8>::dangling();
    unsafe { d.write(esbmc::any_u8()) };
}
