// Each element has no bytes, whatever the length, but an alignment.
#[repr(align(8))]
struct Z;

fn main() {
    let p = std::ptr::slice_from_raw_parts_mut(4 as *mut Z, 2);
    drop(unsafe { Box::from_raw(p) });
}
