struct Item {
    weight: i32,
    name: char,
}

fn main() {
    let items = [
        Item { weight: 3, name: 'a' },
        Item { weight: -7, name: 'b' },
        Item { weight: 5, name: 'c' },
    ];
    let target = 4;
    let near = items.iter().min_by_key(|i| (i.weight - target).abs()).unwrap();
    let far = items.iter().max_by_key(|i| (i.weight - target).abs()).unwrap();
    assert!(near.name == 'a' && far.name == 'b');
    assert!(items[..0].iter().max_by_key(|i| i.weight).is_none());
}
