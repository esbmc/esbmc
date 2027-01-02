trait Super {}
trait Sub: Super {}
impl Super for u8 {}
impl Sub for u8 {}

fn main() {
    let b = Box::into_raw(Box::new(7u8));
    let p: *const dyn Sub = b;
    let q: *const dyn Super = p;
    unsafe { drop(Box::from_raw(b)) };
    let _r: &dyn Super = unsafe { *(&raw const q as *const &dyn Super) };
}
