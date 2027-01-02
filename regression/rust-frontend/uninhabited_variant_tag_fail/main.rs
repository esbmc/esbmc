enum Void {}
#[allow(dead_code)]
enum E { A(u32), B(Void), C }
#[inline(never)]
fn which(e: &E) -> u32 { match e { E::A(_) => 1, E::C => 3, _ => 2 } }
fn main() {
    let mut e = E::A(5);
    unsafe { *(&raw mut e as *mut u32) = 1 };
    assert!(which(&e) == 2);
    let _ = E::C;
}
