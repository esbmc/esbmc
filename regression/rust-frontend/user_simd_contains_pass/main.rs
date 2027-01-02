mod std {
    pub mod str {
        pub mod pattern {
            pub fn simd_contains(a: &str, b: &str) -> Option<bool> {
                Some(a.len() == b.len())
            }
        }
    }
}

fn main() {
    assert!(std::str::pattern::simd_contains("a", "bc").is_some());
}
