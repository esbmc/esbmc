#[repr(u8)]
enum Level {
    Low = 1,
    High = 200,
}

fn main() {
    let level = if esbmc::any_bool() { Level::Low } else { Level::High };
    let n = level as i32;
    assert!(n == 1 || n == 200);
    assert!(n != 200);
}
