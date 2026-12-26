enum Void {}

fn main() {
    let p = std::ptr::NonNull::<Void>::dangling();
    let _r = unsafe { p.as_ref() };
}
