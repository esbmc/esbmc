#[repr(C)]
#[derive(Clone, Copy)]
struct Key {
    shift: bool,
    letter: char,
}

union Bits {
    key: Key,
    raw: u64,
}

fn main() {
    let b = Bits { key: Key { shift: true, letter: 'a' } };
    let raw = unsafe { b.raw };
    assert!(raw & 1 == 1);
}
