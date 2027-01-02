trait A {}
trait B {}
impl A for u8 {}
impl B for u8 {}

// Only the vtable of a raw pointer must be valid, not the address.
fn main() {
    let p: *const dyn A = {
        let x = 7u8;
        &raw const x
    };
    let null: *const dyn A = std::ptr::null::<u8>();
    let (p, null) = unsafe { (*&raw const p, *&raw const null) };
    assert!(!p.is_null() && null.is_null());
}
