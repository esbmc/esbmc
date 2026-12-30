#[derive(Clone, Copy)]
enum Item<'a> {
    Letter(char),
    Number(&'a u32),
}

fn sum(item: &Item) -> u32 {
    let item = *item;
    match item {
        Item::Letter(c) => c as u32,
        Item::Number(n) => *n,
    }
}

fn main() {
    let n = esbmc::any_u32();
    let x = esbmc::any_u32();
    esbmc::assume(x < 0xd800);
    let mut items = [Item::Number(&n), Item::Letter('a')];
    if let Item::Letter(c) = &mut items[1] {
        unsafe { *(c as *mut char as *mut u32) = x };
    }
    assert!(sum(&items[0]) == n);
    assert!(sum(&items[1]) == x);
}
