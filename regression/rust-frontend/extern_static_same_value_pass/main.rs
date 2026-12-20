extern "C" {
    static LIMIT: u8;
    static ENABLED: bool;
}

fn main() {
    let first = unsafe { LIMIT };
    let second = unsafe { LIMIT };
    assert!(first == second);
    let on = unsafe { ENABLED };
    assert!(on == unsafe { ENABLED });
    esbmc::assume(first == 7);
    assert!(unsafe { LIMIT } == 7);
}
