fn main() {
    let s = "abcabc";
    assert_eq!(s.rfind('b'), Some(4));
    assert_eq!(s.rfind('a'), Some(3));
    assert_eq!(s.rfind('z'), None);
    assert_eq!("".rfind('a'), None);
    assert_eq!("é-é".rfind('é'), Some(3));
    assert_eq!("héllo".rfind('l'), Some(4));
    assert_eq!("abcabc".rsplit_once('b'), Some(("abca", "c")));
    assert_eq!(s.rmatches('c').count(), 2);
}
