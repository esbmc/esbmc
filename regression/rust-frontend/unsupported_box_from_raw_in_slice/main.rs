#![feature(allocator_api)]

fn main() {
    let b: Box<[u8]> = Box::new([1, 2]);
    let (p, a) = Box::into_raw_with_allocator(b);
    let b = unsafe { Box::from_raw_in(p, a) };
    assert!(b.len() == 2);
}
