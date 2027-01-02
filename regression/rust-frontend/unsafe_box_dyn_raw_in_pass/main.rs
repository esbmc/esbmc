#![feature(allocator_api, box_vec_non_null)]
use std::alloc::Global;

trait Value {
    fn get(&self) -> u64;
}
impl Value for u8 {
    fn get(&self) -> u64 {
        (*self).into()
    }
}
impl Value for u64 {
    fn get(&self) -> u64 {
        *self
    }
}

fn main() {
    let x = esbmc::any_u64();
    let a: Box<dyn Value> = if x > 9 { Box::new(x) } else { Box::new(7u8) };
    let y = a.get();
    let (p, _) = Box::into_raw_with_allocator(a);
    let a = unsafe { Box::from_raw_in(p, Global) };
    let a = unsafe { Box::from_non_null(Box::into_non_null(a)) };
    let (p, _) = Box::into_non_null_with_allocator(a);
    let a = unsafe { Box::from_non_null_in(p, Global) };
    assert!(a.get() == y && (y == x || y == 7));
}
