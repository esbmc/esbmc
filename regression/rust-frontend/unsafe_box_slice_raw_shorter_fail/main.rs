// The box would free its memory with a layout that did not allocate it.
fn main() {
    let a: Box<[u32]> = Box::new([1, 2]);
    let p = Box::into_raw(a) as *mut u32;
    let p = std::ptr::slice_from_raw_parts_mut(p, 1);
    drop(unsafe { Box::from_raw(p) });
}
