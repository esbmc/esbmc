// A call through a pointer would not check the contract.
#![feature(downcast_unchecked)]
use std::any::Any;

fn main() {
    let x = esbmc::any_u8();
    let any: &dyn Any = &x;
    let get: unsafe fn(&dyn Any) -> &i8 = <dyn Any>::downcast_unchecked_ref::<i8>;
    assert!(*unsafe { get(any) } == x as i8);
}
