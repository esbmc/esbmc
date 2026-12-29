use std::alloc::Layout;
fn main() {
    let size = esbmc::any_usize();
    let align = esbmc::any_usize();
    esbmc::assume(align.is_power_of_two());
    esbmc::assume(size <= isize::MAX as usize - (align - 1));
    let l = unsafe { Layout::from_size_align_unchecked(size, align) };
    assert!(l.size() == size && l.align() == align);
}
