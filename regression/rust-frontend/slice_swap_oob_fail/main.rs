fn main() {
    let mut v = [(1u8, 2u32), (3, 4)];
    let i = esbmc::any_usize();
    esbmc::assume(i < 3);
    v.swap(0, i);
}
