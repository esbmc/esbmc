fn main() {
    let (n, letter) = (-5i32, 'a');
    // `-`, `0` without a width and `#` change nothing here.
    let s = format!("{0:04}|{0:x}|{0:-}|{0:0}|{0:#}|{1:^5}|{0:+}", n, letter);
    assert!(s.as_str() == "-005|fffffffb|-5|-5|-5|  a  |-5");
}
