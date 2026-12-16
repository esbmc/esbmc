fn main() {
    let mut x = esbmc::any_u32();
    let p = &raw mut x;
    // Two `&mut` to one place are undefined behaviour: the pointees overlap.
    unsafe { core::mem::swap(&mut *p, &mut *p) };
}
