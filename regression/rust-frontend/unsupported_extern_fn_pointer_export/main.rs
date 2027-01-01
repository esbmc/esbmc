extern "C" {
    fn next(x: u32) -> u32;
}

static mut CALLS: u8 = 0;

#[no_mangle]
extern "C" fn count() {
    unsafe { CALLS += 1 };
}

fn main() {
    let f: unsafe extern "C" fn(u32) -> u32 = next;
    unsafe {
        f(1);
        assert!(CALLS == 0);
    }
}
