enum Void {}

fn main() {
    let p = std::ptr::slice_from_raw_parts_mut(1 as *mut Void, 1);
    std::mem::forget(unsafe { Box::from_raw(p) });
}
