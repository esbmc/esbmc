fn main() {
    // Three characters, two and one.
    let (c, d, e) = ('\u{390}', 'ŉ', 'x');
    assert!(c.to_uppercase().count() == 3);
    assert!(c.to_uppercase().last() == Some('\u{301}'));
    assert!(c.to_uppercase().nth(1) == Some('\u{308}'));
    assert!(c.to_uppercase().nth_back(2) == Some('\u{399}'));
    assert!(c.to_uppercase().rev().eq(['\u{301}', '\u{308}', '\u{399}']));
    let mut upper = d.to_uppercase();
    assert!(upper.size_hint() == (2, Some(2)));
    assert!(upper.next_back() == Some('N'));
    let rest = upper.clone();
    assert!(upper.next() == Some('ʼ'));
    assert!(upper.next() == None);
    assert!(rest.len() == 1);
    let mut lower = e.to_lowercase();
    let boxed: &mut dyn Iterator<Item = char> = &mut lower;
    assert!(boxed.next() == Some('x'));
    assert!(boxed.next() == None);
    assert!('\0'.to_uppercase().eq(['\0']));
    let mut count = 0;
    for (a, b) in c.to_uppercase().zip(['\u{399}', '\u{308}', '\u{301}']) {
        assert!(a == b);
        count += 1;
    }
    assert!(count == 3);
}
