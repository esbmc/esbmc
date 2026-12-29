#[repr(C)]
#[derive(Clone, Copy)]
struct Entry {
    id: u8,
    flags: [bool; 2],
}

fn main() {
    let bytes = [esbmc::any_u8(), 1, esbmc::any_u8()];
    esbmc::assume(bytes[2] < 2);
    let entry = unsafe { *(&bytes as *const [u8; 3] as *const Entry) };
    assert!(entry.id == bytes[0] && entry.flags[0]);
    assert!(entry.flags[1] == (bytes[2] == 1));
}
