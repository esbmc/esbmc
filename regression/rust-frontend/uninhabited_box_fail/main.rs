enum Void {}

fn main() {
    let p = Box::into_raw(Box::new(()));
    let b = unsafe { (&raw const p as *const Box<Void>).read() };
    std::mem::forget(b);
}
