trait A {}
trait B {}
impl A for u8 {}
impl B for u8 {}

fn read(p: *const Option<*const dyn B>) -> bool {
    unsafe { *p }.is_some()
}

// A `None` holds no pointer.
fn main() {
    let x = 7u8;
    let some = esbmc::any_bool();
    let b: Option<*const dyn B> = if some { Some(&raw const x) } else { None };
    assert!(read(&raw const b) == some);
}
