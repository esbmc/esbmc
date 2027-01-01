// The contract is that of the call: nothing reads the reference, and no value of
// the program is a `()` behind a `dyn Any`.
#![feature(downcast_unchecked)]
use std::any::Any;

fn main() {
    let x = esbmc::any_u8();
    let any: &(dyn Any + Send + Sync) = &x;
    let _wrong = unsafe { any.downcast_unchecked_ref::<()>() };
}
