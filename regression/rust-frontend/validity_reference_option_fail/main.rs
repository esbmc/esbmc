fn main() {
    let address = 3usize;
    let p = &raw const address as *const Option<&u32>;
    let o = unsafe { p.read() };
    assert!(o.is_some());
}
