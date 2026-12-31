#[repr(u8)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
enum Item {
    Flags([bool; 2]),
    Bytes([u8; 2]),
}

fn main() {
    let x = esbmc::any_u8();
    let bytes = [1, x, 7];
    let item = unsafe { *(&bytes as *const [u8; 3] as *const Item) };
    match item {
        Item::Flags(_) => unreachable!(),
        Item::Bytes(b) => assert!(b == [x, 7]),
    }
    let pair = unsafe { *(&raw const bytes as *const [u8; 2]) };
    assert!(pair[1] == x);
    let some = Some(&x);
    let p = &raw const some;
    assert!(unsafe { *p }.is_some_and(|r| *r == x));
}
