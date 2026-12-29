enum Void {}
#[allow(dead_code)]
enum E { A(char), C, B(Void), D }
fn main() {
    let mut e = E::A('a');
    if let E::A(c) = &mut e { unsafe { *(c as *mut char as *mut u32) = 0x11_0001 }; }
    let f = unsafe { (&raw const e).read() };
    let _ = (f, E::C, E::D);
}
