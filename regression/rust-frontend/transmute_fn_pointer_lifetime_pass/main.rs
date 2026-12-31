fn read<'a>(x: &'a u8, _y: &u8) -> &'a u8 {
    x
}

fn main() {
    let (x, y) = (esbmc::any_u8(), 3);
    let pointer = read as *const ();
    let f: for<'b, 'c> fn(&'b u8, &'c u8) -> &'b u8 = unsafe { std::mem::transmute(pointer) };
    assert!(*f(&x, &y) == x);
}
