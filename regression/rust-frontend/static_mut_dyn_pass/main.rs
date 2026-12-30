static mut D: Option<&'static dyn Fn() -> u8> = None;

fn three() -> u8 {
    3
}

fn main() {
    let first = esbmc::any_bool();
    unsafe {
        assert!(D.is_none());
        D = if first { Some(&three) } else { Some(&|| 4) };
        assert!(D.unwrap()() == if first { 3 } else { 4 });
    }
}
