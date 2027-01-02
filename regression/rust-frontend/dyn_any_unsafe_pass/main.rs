// A crate with `unsafe` code may still compare `TypeId`s and downcast.
use std::any::{Any, TypeId};

fn main() {
    let x = esbmc::any_u8();
    let any: &dyn Any = &x;
    let found = any.downcast_ref::<u8>().unwrap() as *const u8;
    assert!(unsafe { *found } == x);
    assert!(any.type_id() == TypeId::of::<u8>());
    assert!(any.downcast_ref::<i8>().is_none());
}
