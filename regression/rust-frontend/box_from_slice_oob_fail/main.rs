fn main() {
    let b: Box<[u16]> = Box::from(&[1u16, 2][..]);
    let i = esbmc::any_usize();
    esbmc::assume(i <= 2);
    let _x = unsafe { *b.as_ptr().wrapping_add(i) };
}
