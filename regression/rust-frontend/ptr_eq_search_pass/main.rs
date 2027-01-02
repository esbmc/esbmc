// A search by identity among objects that compare equal by value.
#[derive(PartialEq)]
struct Item {
    key: u8,
}

fn position(items: &[&Item], wanted: &Item) -> usize {
    let mut i = 0;
    while i < items.len() {
        if std::ptr::eq(items[i], wanted) {
            return i;
        }
        i += 1;
    }
    items.len()
}

fn main() {
    let key = esbmc::any_u8();
    let (a, b, c) = (Item { key }, Item { key }, Item { key });
    let items = [&a, &b];
    assert!(position(&items, &a) == 0);
    assert!(position(&items, &b) == 1);
    assert!(position(&items, &c) == 2);
}
