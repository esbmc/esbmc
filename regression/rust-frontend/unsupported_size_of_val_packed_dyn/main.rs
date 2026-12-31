use std::mem::ManuallyDrop;

trait Value {}
impl Value for u32 {}
#[repr(C, packed)]
struct S<T: ?Sized> {
    head: u8,
    tail: ManuallyDrop<T>,
}

fn main() {
    let s = S { head: 4, tail: ManuallyDrop::new(5u32) };
    let d: &S<dyn Value> = &s;
    assert!(std::mem::size_of_val(d) == 5 && s.head == 4);
}
