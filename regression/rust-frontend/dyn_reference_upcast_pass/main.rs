trait Super {
    fn id(&self) -> u8;
}
trait Sub: Super {}
impl Super for u8 {
    fn id(&self) -> u8 {
        *self
    }
}
impl Sub for u8 {}

fn main() {
    let x = esbmc::any_u8();
    let p: *const dyn Sub = &raw const x;
    let q: *const dyn Super = p;
    let r: &dyn Super = unsafe { *(&raw const q as *const &dyn Super) };
    assert!(r.id() == x);
}
