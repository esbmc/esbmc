mod std {
    pub mod sync {
        use ::std::sync::atomic::{AtomicU32, Ordering::SeqCst};

        pub struct Inner {
            pub state_and_queued: AtomicU32,
        }
        pub struct Once {
            pub inner: Inner,
        }
        impl Once {
            pub fn wait(&self) {
                assert!(self.inner.state_and_queued.load(SeqCst) != 0);
            }
        }
    }
}

fn main() {
    let state_and_queued = ::std::sync::atomic::AtomicU32::new(0);
    let inner = std::sync::Inner { state_and_queued };
    std::sync::Once { inner }.wait();
}
