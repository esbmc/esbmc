enum Next<I: Iterator> {
    Item(I::Item),
    Rest(I),
}

fn main() {
    let x = esbmc::any_i16();
    let mut values = IntoIterator::into_iter([x, 1]);
    let next = match values.next() {
        Some(item) if item < 0 => Next::Item(item),
        _ => Next::Rest(values),
    };
    match next {
        Next::Item(item) => assert!(item != -300),
        Next::Rest(mut rest) => assert!(rest.next() == Some(1)),
    }
}
