struct Hooks {
    first: Option<fn(u8) -> u8>,
    second: fn(u8) -> u8,
}

fn inc(x: u8) -> u8 {
    x.wrapping_add(1)
}

fn main() {
    let none = unsafe { Box::<Option<fn(u8) -> u8>>::new_zeroed().assume_init() };
    assert!(none.is_none());
    let mut b = Box::<Hooks>::new_zeroed();
    unsafe { (&raw mut (*b.as_mut_ptr()).second).write(inc) };
    let b = unsafe { b.assume_init() };
    let x = esbmc::any_u8();
    assert!(b.first.is_none() && (b.second)(x) == x.wrapping_add(1));
}
