enum Tag {
    A(u8),
    B(u8),
}

struct State {
    tag: Tag,
    count: u8,
}

// The bug is deeper than the bound. A tag kept over the havoc would prove it absent.
fn main() {
    let mut state = State { tag: Tag::A(1), count: 0 };
    while esbmc::any_bool() {
        state.count = state.count.wrapping_add(1);
        if state.count == 9 {
            state.tag = Tag::B(state.count);
        }
        assert!(matches!(state.tag, Tag::A(_)));
    }
}
