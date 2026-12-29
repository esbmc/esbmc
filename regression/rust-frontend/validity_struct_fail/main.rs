#[repr(C)]
#[derive(Clone, Copy)]
struct Entry {
    id: u8,
    flags: [bool; 2],
}

fn main() {
    let bytes = [9, 1, esbmc::any_u8()];
    let entry = unsafe { *(&bytes as *const [u8; 3] as *const Entry) };
    assert!(entry.id == 9);
}
