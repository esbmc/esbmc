trait Super {
    fn get(&self) -> u8;
}
trait Sub: Super {}
impl Super for u8 {
    fn get(&self) -> u8 {
        *self
    }
}
impl Sub for u8 {}

fn main() {
    let x = 7u8;
    let sup: *const dyn Super = &raw const x;
    let _sub: *const dyn Sub = &raw const x;
    let bad: *const dyn Sub = unsafe { *(&raw const sup as *const *const dyn Sub) };
    let up: *const dyn Super = bad;
    assert!(unsafe { (*up).get() } == 7);
}
