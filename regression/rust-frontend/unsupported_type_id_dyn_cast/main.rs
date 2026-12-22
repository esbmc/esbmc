// The cast from `dyn Any` no longer names the `TypeId` behind the pointer.
use std::any::{Any, TypeId};

fn main() {
    let id = TypeId::of::<u8>();
    let object: &dyn Any = &id;
    let bits = object as *const dyn Any as *const u64;
    assert!(unsafe { *bits } & 1 == 0);
}
