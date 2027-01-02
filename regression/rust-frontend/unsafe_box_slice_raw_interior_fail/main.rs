fn main() {
    let a: Box<[u8]> = Box::new([1, 2, 3]);
    let p = Box::into_raw(a) as *mut u8;
    let p = std::ptr::slice_from_raw_parts_mut(unsafe { p.add(1) }, 2);
    drop(unsafe { Box::from_raw(p) });
}
