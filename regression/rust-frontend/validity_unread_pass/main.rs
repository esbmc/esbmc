use std::mem::MaybeUninit;

#[repr(C)]
#[derive(Clone, Copy)]
struct Slot {
    used: bool,
    value: MaybeUninit<bool>,
}

fn main() {
    let mut bytes = [0, esbmc::any_u8()];
    let p = &raw mut bytes as *mut Slot;
    let slot = unsafe { *p };
    assert!(!slot.used);
    unsafe { *(&raw mut bytes[1] as *mut bool) = true };
    assert!(bytes[1] == 1);
}
