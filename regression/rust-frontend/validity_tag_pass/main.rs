#[repr(u8)]
#[allow(dead_code)]
#[derive(Clone, Copy)]
enum Item {
    Flag(bool),
    Byte(u8),
}

fn main() {
    let bytes = [esbmc::any_u8(), 7];
    esbmc::assume(bytes[0] < 2);
    let p = &bytes as *const [u8; 2] as *const Item;
    let tag = unsafe {
        match *p {
            Item::Flag(_) => 0,
            Item::Byte(_) => 1,
        }
    };
    assert!(tag == bytes[0]);
}
