use std::alloc::Layout;
fn main() {
    let size = esbmc::any_usize();
    let align = esbmc::any_usize();
    esbmc::assume(!align.is_power_of_two());
    let _ = unsafe { Layout::from_size_align_unchecked(size, align) };
}
