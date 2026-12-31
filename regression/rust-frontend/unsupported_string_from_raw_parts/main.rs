fn main() {
    let mut s = String::from("ab");
    let p = s.as_mut_ptr();
    std::mem::forget(s);
    let t = unsafe { String::from_raw_parts(p, 2, 2) };
    assert!(t.len() == 2);
}
