//! Worker pool that streams items through `work` and hands results to `sink` in input order.

use std::collections::BTreeMap;
use std::sync::mpsc::sync_channel;
use std::sync::{Arc, Mutex};

pub fn run_ordered<T: Send, R: Send>(
    threads: usize,
    input: impl Iterator<Item = T> + Send,
    work: impl Fn(T) -> R + Sync,
    mut sink: impl FnMut(R),
) {
    let workers = threads.max(1);
    let (tx_in, rx_in) = sync_channel::<(usize, T)>(4 * workers);
    // 32 * workers output buffer prevents head-of-line GPU stalls behind ultra-long reads while staying memory-bounded
    let (tx_out, rx_out) = sync_channel::<(usize, R)>(32 * workers);
    let work = &work;
    std::thread::scope(|sc| {
        let rx_in = Arc::new(Mutex::new(rx_in));
        sc.spawn(move || {
            for (i, t) in input.enumerate() {
                if tx_in.send((i, t)).is_err() {
                    break;
                }
            }
        });
        for _ in 0..workers {
            let (tx_out, rx_in) = (tx_out.clone(), Arc::clone(&rx_in));
            sc.spawn(move || loop {
                let next = rx_in.lock().unwrap().recv();
                match next {
                    Ok((i, t)) => {
                        if tx_out.send((i, work(t))).is_err() {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            });
        }
        // drop our Arc ref so if sink panics and workers exit, rx_in closes and unblocks the producer
        drop(rx_in);
        drop(tx_out);
        let mut next = 0;
        let mut pending = BTreeMap::new();
        for (i, r) in rx_out {
            pending.insert(i, r);
            while let Some(r) = pending.remove(&next) {
                sink(r);
                next += 1;
            }
        }
    });
}

#[test]
fn keeps_order() {
    let mut out = Vec::new();
    run_ordered(4, 0..200u64, |x| {
        std::thread::sleep(std::time::Duration::from_micros((x * 7919) % 300));
        x * 2
    }, |r| out.push(r));
    assert_eq!(out, (0..200).map(|x| x * 2).collect::<Vec<_>>());
}
