enum Void {}
#[allow(dead_code)]
enum E { A(u32), B(Void), C }
fn main() {
    let mut e = E::A(5);
    let p = &raw mut e;
    unsafe { *(p as *mut u32) = 1 };
    let f = unsafe { p.read() };
    let _ = (f, E::C);
}
