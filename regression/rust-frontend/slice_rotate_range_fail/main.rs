fn main() {
    let k = usize::from(esbmc::any_u8());
    esbmc::assume(k <= 4);
    let mut a = [1.5f32, 2.5, 3.5];
    a.rotate_left(k);
}
