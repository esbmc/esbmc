#![feature(allocator_api)]

fn main() {
    let b = Box::<u32>::try_new_uninit().unwrap();
    let _b = unsafe { b.assume_init() };
}
