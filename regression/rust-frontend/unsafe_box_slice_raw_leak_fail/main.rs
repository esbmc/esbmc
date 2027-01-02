fn main() {
    let a: Box<[u8]> = Box::new([1, 2]);
    let a = unsafe { Box::from_raw(Box::into_raw(a)) };
    let _p = Box::into_raw(a);
}
