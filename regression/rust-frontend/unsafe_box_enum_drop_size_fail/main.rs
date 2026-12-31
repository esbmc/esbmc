enum Side<'a> {
    Left(&'a u8),
    Right(&'a u8),
}

fn main() {
    let x = esbmc::any_u8();
    let mut boxed = Box::new(Side::Left(&1));
    let sides: Box<[Side]> = Box::new([Side::Right(&x), Side::Left(&x)]);
    let first = Box::leak(sides).as_mut_ptr();
    let slot = (&raw mut boxed).cast::<*mut Side>();
    unsafe {
        drop(Box::from_raw(slot.read()));
        slot.write(first);
    }
    assert!(matches!(*boxed, Side::Right(p) if *p == x));
}
