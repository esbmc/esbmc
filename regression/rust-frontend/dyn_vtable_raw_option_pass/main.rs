trait A {}
trait B {}
impl A for u8 {}
impl B for u8 {}

// A `None` holds no pointer.
fn main() {
    let x = 7u8;
    let some = esbmc::any_bool();
    let mut b: Option<*const dyn B> = None;
    let p = &raw mut b;
    if some {
        unsafe { *p = Some(&raw const x) };
    }
    let read = b;
    assert!(read.is_some() == some);
}
