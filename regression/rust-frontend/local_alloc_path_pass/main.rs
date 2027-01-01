use std::alloc::Layout;

// The path of a function of alloc that the frontend models.
mod alloc {
    pub mod sync {
        use std::alloc::Layout;
        pub fn arcinner_layout_for_value_layout(layout: Layout) -> Layout {
            layout
        }
    }
}

fn main() {
    let layout = alloc::sync::arcinner_layout_for_value_layout(Layout::new::<u32>());
    assert!(layout.size() == 4);
}
