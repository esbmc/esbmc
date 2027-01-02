enum Void {}
fn main() {
    let x = 1u8;
    let p = &raw const x as *const Void;
    let v = unsafe { p.read() };
    std::mem::forget(v);
}
