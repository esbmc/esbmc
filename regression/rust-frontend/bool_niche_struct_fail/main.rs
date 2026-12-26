struct Entry {
    key: u16,
    live: bool,
}
fn main() {
    let mut o = Some(Entry { key: 7, live: true });
    if let Some(e) = &mut o {
        unsafe { *(&raw mut e.live as *mut u8) = 2 };
        e.key = 1;
    }
    assert!(o.is_some());
}
