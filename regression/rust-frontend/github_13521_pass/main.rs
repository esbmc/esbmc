struct Z;

fn main() {
    let p = std::ptr::NonNull::<Z>::dangling().as_ptr();
    drop(unsafe { Box::from_raw(p) });
    drop(unsafe { Box::from_raw(1usize as *mut Z) });
}
