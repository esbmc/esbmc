fn main() {
    let x = esbmc::any_u16();
    let a: Box<[u16]> = Box::new([x, 1, 2]);
    let a = unsafe { Box::from_raw(Box::into_raw(a)) };
    assert!(a.len() == 3 && a[0] == x && a[2] == 2);

    let s: Box<str> = Box::from("abc");
    let s = unsafe { Box::from_raw(Box::into_raw(s)) };
    assert!(&*s == "abc");

    let empty: Box<[u16]> = Box::new([]);
    let empty = unsafe { Box::from_raw(Box::into_raw(empty)) };
    assert!(empty.is_empty());

    let units: Box<[()]> = Box::new([(), ()]);
    let units = unsafe { Box::from_raw(Box::into_raw(units)) };
    assert!(units.len() == 2);
}
