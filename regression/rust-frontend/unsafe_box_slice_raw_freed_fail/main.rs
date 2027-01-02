fn main() {
    let a: Box<[u8]> = Box::new([1, 2, 3]);
    let p = Box::into_raw(a);
    drop(unsafe { Box::from_raw(p) });
    drop(unsafe { Box::from_raw(p) });
}
