#![feature(allocator_api)]

fn main() {
    let mut b = Box::<[u32]>::try_new_uninit_slice(2).unwrap();
    b[1].write(esbmc::any_u32());
    let _b = unsafe { b.assume_init() };
}
