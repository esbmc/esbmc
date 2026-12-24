#[repr(u8)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
enum Item {
    Flag(bool),
    Byte(u8),
}

fn main() {
    let bytes = [1, esbmc::any_u8()];
    let item = unsafe { *(&bytes as *const [u8; 2] as *const Item) };
    match item {
        Item::Flag(_) => {}
        Item::Byte(b) => assert!(b < 2),
    }
}
