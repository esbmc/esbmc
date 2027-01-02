use std::alloc::Layout;
fn main() {
    let size = esbmc::any_usize();
    esbmc::assume(size > isize::MAX as usize);
    let _ = unsafe { Layout::from_size_align_unchecked(size, 1) };
}
