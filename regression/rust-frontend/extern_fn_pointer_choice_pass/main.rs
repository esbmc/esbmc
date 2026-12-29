extern "C" {
    fn next(x: u32) -> u32;
}

unsafe extern "C" fn three(_: u32) -> u32 {
    3
}

fn main() {
    let known = esbmc::any_bool();
    let f: unsafe extern "C" fn(u32) -> u32 = if known { three } else { next };
    let x = unsafe { f(1) };
    assert!(!known || x == 3);
}
