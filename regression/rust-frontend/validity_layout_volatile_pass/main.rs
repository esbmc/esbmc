#[derive(Clone, Copy)]
enum Item<'a> {
    Flag(bool),
    Number(&'a u32),
}

fn main() {
    let n = 7;
    let x = esbmc::any_u8();
    esbmc::assume(x < 2);
    let mut items = [Item::Number(&n), Item::Flag(true)];
    if let Item::Flag(b) = &mut items[1] {
        unsafe { *(b as *mut bool as *mut u8) = x };
    }
    let copy = unsafe { std::ptr::read_volatile(&items) };
    assert!(matches!(copy[0], Item::Number(&7)));
    assert!(matches!(copy[1], Item::Flag(_)));
}
