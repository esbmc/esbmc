enum Void {}

fn main() {
    let p = std::ptr::NonNull::<Void>::dangling().as_ptr();
    let x = esbmc::any_u8();
    if x > 7 && x < 8 {
        let _v = unsafe { std::ptr::read(p) };
    }
    let q = std::ptr::NonNull::<()>::dangling().as_ptr();
    unsafe { std::ptr::read(q) };
}
