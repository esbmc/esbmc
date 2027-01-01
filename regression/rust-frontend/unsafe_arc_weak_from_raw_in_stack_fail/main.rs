#![feature(allocator_api)]
use std::alloc::Global;
use std::sync::Weak;

fn main() {
    let x = esbmc::any_u32();
    let w = unsafe { Weak::from_raw_in(&x, Global) };
    std::mem::forget(w);
}
