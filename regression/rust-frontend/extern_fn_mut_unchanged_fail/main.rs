extern "C" {
    fn clear(x: &mut i16);
}

fn main() {
    let mut x = esbmc::any_i16();
    let y = x;
    unsafe { clear(&mut x) };
    assert!(x == y);
}
