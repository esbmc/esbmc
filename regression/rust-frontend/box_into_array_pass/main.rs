#![feature(alloc_slice_into_array)]

fn main() {
    let x = esbmc::any_u32();
    let s: Box<[u32]> = Box::new([1, x, 3]);
    let a: Box<[u32; 3]> = s.into_array().unwrap();
    assert!(a[1] == x && a[2] == 3);
}
