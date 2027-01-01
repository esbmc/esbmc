extern "C" {
    fn next(x: u32) -> u32;
}

fn call(f: Option<unsafe extern "C" fn(u32) -> u32>, x: u32) -> Option<u32> {
    f.map(|f| unsafe { f(x) })
}

fn main() {
    assert!(call(None, 0).is_none());
    assert!(call(Some(next), 0).is_some());
}
