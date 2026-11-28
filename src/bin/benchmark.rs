use reqwest::Client;
use serde_json::json;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::Mutex;

#[tokio::main]
async fn main() {
    let url = "http://127.0.0.1:8080/api/v1/rtb/bid";
    let total_requests: usize = 20_000;
    let concurrency: usize = 100; // 100 параллельных асинхронных воркеров

    let client = Client::builder()
        .pool_max_idle_per_host(concurrency)
        .tcp_nodelay(true)
        .build()
        .expect("Ошибка создания HTTP-клиента");

    let payload = json!({
        "user_id": 2,
        "page_topic": "путешествия",
        "partner_network": "AdMitad_CPA",
        "floor_ecpm": 500.0
    });

    let completed = Arc::new(AtomicUsize::new(0));
    let errors = Arc::new(AtomicUsize::new(0));
    let latencies = Arc::new(Mutex::new(Vec::with_capacity(total_requests)));

    println!(
        "Запуск RTB-бенчмарка: {} запросов, {} параллельных воркеров...",
        total_requests, concurrency
    );

    let start_all = Instant::now();
    let mut handles = Vec::with_capacity(concurrency);
    let requests_per_worker = total_requests / concurrency;

    for _ in 0..concurrency {
        let client = client.clone();
        let payload = payload.clone();
        let completed = completed.clone();
        let errors = errors.clone();
        let latencies = latencies.clone();

        handles.push(tokio::spawn(async move {
            let mut local_latencies = Vec::with_capacity(requests_per_worker);

            for _ in 0..requests_per_worker {
                let req_start = Instant::now();
                match client.post(url).json(&payload).send().await {
                    Ok(resp) if resp.status().is_success() => {
                        let elapsed_us = req_start.elapsed().as_micros() as u64;
                        local_latencies.push(elapsed_us);
                        completed.fetch_add(1, Ordering::Relaxed);
                    }
                    _ => {
                        errors.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }

            let mut global_lat = latencies.lock().await;
            global_lat.extend(local_latencies);
        }));
    }

    for h in handles {
        let _ = h.await;
    }

    let total_duration = start_all.elapsed();
    let ok_count = completed.load(Ordering::Relaxed);
    let err_count = errors.load(Ordering::Relaxed);
    let rps = ok_count as f64 / total_duration.as_secs_f64();

    let mut all_lat = latencies.lock().await;
    all_lat.sort_unstable();

    let percentile = |p: f64| -> f64 {
        if all_lat.is_empty() {
            return 0.0;
        }
        let idx = ((all_lat.len() as f64 * p).ceil() as usize).saturating_sub(1);
        all_lat[idx] as f64 / 1000.0 // перевод из микросекунд в миллисекунды
    };

    println!("\n================ РЕЗУЛЬТАТЫ RTB БЕНЧМАРКА ================");
    println!("Общее время теста:    {:.2} сек.", total_duration.as_secs_f64());
    println!("Успешных аукционов:   {} (Ошибок: {})", ok_count, err_count);
    println!("Пропускная способность: {:.0} RPS", rps);
    println!("Задержка p50 (медиана): {:.2} мс", percentile(0.50));
    println!("Задержка p95:           {:.2} мс", percentile(0.95));
    println!("Задержка p99:           {:.2} мс", percentile(0.99));
    println!("===========================================================");
}
