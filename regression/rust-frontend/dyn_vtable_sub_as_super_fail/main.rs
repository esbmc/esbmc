trait Super {}
trait Sub: Super {}
impl Super for u8 {}
impl Sub for u8 {}

fn main() {
    let x = 7u8;
    let sub: &dyn Sub = &x;
    let _super: &dyn Super = sub;
    let _r: &dyn Super = unsafe { *(&raw const sub as *const &dyn Super) };
}
