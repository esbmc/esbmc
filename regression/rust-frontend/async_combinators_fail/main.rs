use std::future::{self, Future};
use std::pin::{pin, Pin};
use std::task::{Context, Poll, Waker};

// Pending once, then ready.
struct Yield(bool);
impl Future for Yield {
    type Output = u8;
    fn poll(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<u8> {
        if self.0 {
            return Poll::Ready(3);
        }
        self.0 = true;
        Poll::Pending
    }
}

fn block_on<F: Future>(f: F) -> F::Output {
    let mut f = pin!(f);
    let mut cx = Context::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(value) = f.as_mut().poll(&mut cx) {
            return value;
        }
    }
}

async fn small(x: u8) -> Result<u8, u16> {
    if x > 9 {
        Err(300)
    } else {
        Ok(x)
    }
}
async fn f(x: u8) -> Result<u8, u16> {
    let mut n = 0;
    let y = small(x).await?;
    let polls = future::poll_fn(|_| {
        n += 1;
        if n == 2 {
            Poll::Ready(n)
        } else {
            Poll::Pending
        }
    });
    Ok(y + polls.await + future::ready(4).await + Yield(false).await)
}

fn main() {
    let x = esbmc::any_u8();
    let expected = if x > 8 { Err(300) } else { Ok(x + 9) };
    assert!(block_on(f(x)) == expected);
}
