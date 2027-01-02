#[derive(Clone, Copy, PartialEq)]
enum One {
    Only = 5,
}
fn main() {
    let mut v = vec![One::Only; 2];
    v.push(One::Only);
    assert!(v.len() == 3 && v[2] == One::Only && v.pop() == Some(One::Only));
    assert!(v[0] as i32 == 5 && size_of::<One>() == 0);
    let a = [(One::Only, 1u8), (One::Only, 2)];
    assert!(unsafe { (&raw const a as *const u8).add(1).read() } == 2);
    let e = One::Only;
    let p = &raw const e;
    assert!(unsafe { p.read() } as u8 == 5);
}
