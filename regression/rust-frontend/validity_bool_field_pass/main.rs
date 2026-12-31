#[derive(Clone, Copy)]
struct Entry {
    size: u16,
    used: bool,
}
fn main() {
    let mut e = Entry { size: 5, used: false };
    let x = esbmc::any_u8();
    esbmc::assume(x <= 1);
    unsafe { *(&raw mut e.used as *mut u8) = x };
    let f = e;
    assert!(f.size == 5 && f.used == (x == 1));
}
