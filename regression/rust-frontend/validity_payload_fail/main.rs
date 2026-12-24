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
    let item = unsafe { *(&bytes as *const [u8; 2] as *const Item) };
    let _copy = item;
}
