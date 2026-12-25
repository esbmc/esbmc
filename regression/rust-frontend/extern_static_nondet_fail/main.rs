extern "C" {
    static UNDEFINED: u32;
}

fn main() {
    assert!(unsafe { UNDEFINED } != 1);
}
