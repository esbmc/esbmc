union Empty {
    unit: (),
}

const EMPTY: Empty = Empty { unit: () };

fn main() {
    let _e = EMPTY;
}
