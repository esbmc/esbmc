enum Tag {
    A(u8),
    B(u8),
}

struct State {
    tag: Tag,
    count: u8,
}

// The inductive step must havoc the tag that the loop writes.
fn main() {
    let mut state = State { tag: Tag::A(1), count: 0 };
    while esbmc::any_bool() {
        state.count = state.count.wrapping_add(1);
        if state.count == 3 {
            state.tag = Tag::B(state.count);
        }
        assert!(matches!(state.tag, Tag::A(_)));
    }
}
