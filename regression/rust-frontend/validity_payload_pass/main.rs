#[repr(u8)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
enum Item {
    Flag(bool),
    Byte(u8),
}

fn main() {
    let bytes = [esbmc::any_u8(), esbmc::any_u8()];
    esbmc::assume(bytes[0] == 1 || (bytes[0] == 0 && bytes[1] < 2));
    let item = unsafe { *(&bytes as *const [u8; 2] as *const Item) };
    match item {
        Item::Flag(b) => assert!(b == (bytes[1] == 1)),
        Item::Byte(b) => assert!(b == bytes[1]),
    }
}
