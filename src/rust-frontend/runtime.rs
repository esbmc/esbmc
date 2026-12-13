#![forbid(unsafe_code)]

pub fn any_u8() -> u8 {
    0
}

pub fn assume(condition: bool) {
    assert!(condition);
}
