fn main() {
    let mut x = [b'a', b'b'];
    let p = &raw mut x as *mut [u8] as *mut str;
    drop(unsafe { Box::from_raw(p) });
}
