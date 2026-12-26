enum Void {}

fn main() {
    let p = std::ptr::NonNull::<Void>::dangling().as_ptr();
    drop(unsafe { Box::from_raw(p) });
}
