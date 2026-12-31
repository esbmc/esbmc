fn main() {
    let a = [0u32; 8];
    let i: usize = esbmc::any_usize();
    let j: usize = esbmc::any_usize();
    esbmc::assume(i <= j && j < 8);
    let p = a.as_ptr();
    let d = unsafe { p.add(j).offset_from_unsigned(p.add(i)) };
    assert!(d == j - i);
}
