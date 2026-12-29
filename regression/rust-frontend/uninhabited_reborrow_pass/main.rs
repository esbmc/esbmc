use std::convert::Infallible;
use std::rc::Weak;

fn main() {
    let x = esbmc::any_u8();
    let p = &raw const x as *const Infallible;
    if x > 7 && x < 8 {
        let _r = unsafe { &*p };
    }
    let q = p as *const ();
    let _r = unsafe { &*q };
    let _s = unsafe { &*(p as *const [Infallible; 0]) };
    let bytes = unsafe { &*(p as *const u8) };
    assert!(*bytes == x);
    assert!(Weak::<Infallible>::new().upgrade().is_none());
}
