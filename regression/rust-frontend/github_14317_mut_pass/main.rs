enum Part<'a> {
    Zero(usize),
    Mut(&'a mut u8),
}
fn main() {
    let mut a = 0u8;
    let i = esbmc::any_usize();
    esbmc::assume(i < 2);
    {
        let mut parts = [const { Part::Zero(0) }; 2];
        parts[1] = Part::Mut(&mut a);
        let r = &mut parts[..];
        if let Part::Mut(c) = &mut r[i] {
            **c = 1;
        }
    }
    assert!(a as usize == i);
}
