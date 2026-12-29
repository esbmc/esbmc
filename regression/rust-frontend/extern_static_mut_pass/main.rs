extern "C" {
    static mut COUNTER: u8;
}

fn set(v: u8) {
    unsafe { COUNTER = v };
}

fn main() {
    let v = unsafe { COUNTER };
    set(v.wrapping_add(1));
    assert!(unsafe { COUNTER } == v.wrapping_add(1));
    unsafe { COUNTER = COUNTER.wrapping_add(1) };
    assert!(unsafe { COUNTER } == v.wrapping_add(2));
}
