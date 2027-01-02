// The ranges of `copy_from_slice` overlap in one object.
fn main() {
    let mut a = [1u8, 2, 3, 4];
    let p = a.as_mut_ptr();
    let (x, y) = unsafe {
        (
            std::slice::from_raw_parts_mut(p, 3),
            std::slice::from_raw_parts_mut(p.add(1), 3),
        )
    };
    x.copy_from_slice(y);
}
