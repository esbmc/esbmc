// Both tags are the char's niche: None is 0xffff_ffff, K::C is 0x11_0001.
enum K<'a> {
    A(&'a u8, char),
    B(u8),
    C,
}

fn main() {
    let x = 7u8;
    let mut o = Some(K::A(&x, 'a'));
    if let Some(K::A(_, c)) = &mut o {
        unsafe { *(c as *mut char as *mut u32) = 0xffff_ffff };
    }
    assert!(o.is_none());
    let _ = [Some(K::B(1)), Some(K::C)];
}
