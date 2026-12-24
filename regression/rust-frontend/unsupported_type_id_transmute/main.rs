use std::any::TypeId;

fn main() {
    let bits: u128 = unsafe { std::mem::transmute(TypeId::of::<u8>()) };
    assert!(bits & 1 == 0);
}
