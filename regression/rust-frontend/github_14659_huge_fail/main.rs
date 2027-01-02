// No address space holds all these objects, which must not hide a failure on
// the way to them.
use std::alloc::{alloc, Layout};
fn main() {
    let x = esbmc::any_u8();
    assert!(x != 3, "the failure before the allocations");
    let layout = Layout::from_size_align(8, 1 << 62).unwrap();
    unsafe {
        let all = [alloc(layout), alloc(layout), alloc(layout), alloc(layout)];
        *all[0] = x;
        *all[3] = x;
    }
}
