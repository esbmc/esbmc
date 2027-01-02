enum Void {}
#[allow(dead_code)]
enum E { A(char), C, B(Void), D }
#[inline(never)]
fn which(e: &E) -> u32 { match e { E::A(_) => 1, E::C => 3, E::D => 4, _ => 2 } }
fn main() {
    let mut e = E::A('a');
    unsafe { *(&raw mut e as *mut u32) = 0x11_0001 };
    assert!(which(&e) == 2);
    let _ = (E::C, E::D);
}
