#![feature(alloc_slice_into_array)]

fn main() {
    let n = esbmc::any_usize();
    esbmc::assume(n < 4);
    let s = unsafe { Box::<[u32]>::new_zeroed_slice(n).assume_init() };
    let a: Option<Box<[u32; 2]>> = s.into_array();
    assert!(a.is_some() == (n == 2));
}
