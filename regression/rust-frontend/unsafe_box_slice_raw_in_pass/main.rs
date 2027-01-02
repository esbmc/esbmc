#![feature(allocator_api, box_vec_non_null)]

fn main() {
    let x = esbmc::any_u8();
    let b: Box<[u8]> = Box::new([x, 2]);
    let (p, a) = Box::into_raw_with_allocator(b);
    let b = unsafe { Box::from_raw_in(p, a) };
    let (p, a) = Box::into_non_null_with_allocator(b);
    let b = unsafe { Box::from_non_null_in(p, a) };
    let b = unsafe { Box::from_non_null(Box::into_non_null(b)) };
    assert!(b.len() == 2 && b[0] == x && b[1] == 2);

    let s: Box<str> = Box::from("ab");
    let (p, a) = Box::into_raw_with_allocator(s);
    let s = unsafe { Box::from_raw_in(p, a) };
    let s = unsafe { Box::from_non_null(Box::into_non_null(s)) };
    assert!(&*s == "ab");
}
