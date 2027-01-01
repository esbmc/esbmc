#[repr(C)]
#[derive(Clone, Copy)]
struct S {
    a: u32,
    b: u8,
}
static mut X: S = S { a: 1, b: 2 };
fn main() {
    let mut out = [0u8; 8];
    unsafe { std::ptr::copy_nonoverlapping(&raw const X as *const u8, out.as_mut_ptr(), 8) };
    let i = esbmc::any_usize();
    esbmc::assume(i < 5);
    let v = out[i];
    assert!(i != 4 || v == 2);
}
