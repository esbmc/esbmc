struct Z;

fn main() {
    drop(unsafe { Box::from_raw(std::ptr::null_mut::<Z>()) });
}
