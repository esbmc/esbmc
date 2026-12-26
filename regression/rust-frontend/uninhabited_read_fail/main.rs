enum Void {}

fn main() {
    let p = std::ptr::NonNull::<Void>::dangling().as_ptr();
    let _v = unsafe { std::ptr::read(p) };
}
