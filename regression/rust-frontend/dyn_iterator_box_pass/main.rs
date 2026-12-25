// `Box<dyn Iterator>` over two concrete iterators of core.
fn steps(up: bool) -> Box<dyn Iterator<Item = u8>> {
    if up {
        Box::new(0..3)
    } else {
        Box::new((0..3).rev())
    }
}

fn main() {
    let up = esbmc::any_bool();
    let mut it = steps(up);
    let first = it.next();
    assert!(it.next() == Some(1));
    let last = it.next();
    assert!(it.next().is_none());
    assert!(first == Some(if up { 0 } else { 2 }) && last == Some(if up { 2 } else { 0 }));
}
