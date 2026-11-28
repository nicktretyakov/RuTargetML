use actix_web::{get, post, web, App, HttpResponse, HttpServer, Responder};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine as _};
use clickhouse::{Client, Row};
use dashmap::DashMap;
use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use sha2::Sha256;
use smartcore::linalg::basic::matrix::DenseMatrix;
use smartcore::neighbors::knn_classifier::KNNClassifier;
use std::collections::{HashMap, HashSet};
use std::env;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;
use uuid::Uuid;

type HmacSha256 = Hmac<Sha256>;

// ==========================================
// 1. КОНФИГУРАЦИЯ И РОТАЦИЯ КЛЮЧЕЙ HMAC
// ==========================================

#[derive(Clone)]
struct AppConfig {
    server_addr: String,
    ch_url: String,
    ch_db: String,
    ch_user: String,
    ch_password: String,
    active_key_id: String,
    hmac_keyring: HashMap<String, Vec<u8>>,
    token_ttl_secs: u64,
}

impl AppConfig {
    fn from_env() -> Self {
        let _ = dotenvy::dotenv();

        let server_addr = env::var("SERVER_ADDR").unwrap_or_else(|_| "127.0.0.1:8080".into());
        let ch_url = env::var("CLICKHOUSE_URL").unwrap_or_else(|_| "http://127.0.0.1:8123".into());
        let ch_db = env::var("CLICKHOUSE_DB").unwrap_or_else(|_| "rutarget_analytics".into());
        let ch_user = env::var("CLICKHOUSE_USER").unwrap_or_else(|_| "default".into());
        let ch_password = env::var("CLICKHOUSE_PASSWORD").unwrap_or_default();
        let token_ttl_secs = env::var("BID_TOKEN_TTL_SECS")
            .unwrap_or_else(|_| "3600".into())
            .parse()
            .unwrap_or(3600);

        let keys_raw = env::var("HMAC_KEYS")
            .unwrap_or_else(|_| "v1:default_dev_secret_key_change_in_prod".into());

        let mut hmac_keyring = HashMap::new();
        let mut active_key_id = String::new();

        for (idx, pair) in keys_raw.split(',').enumerate() {
            if let Some((kid, secret)) = pair.split_once(':') {
                let kid_clean = kid.trim().to_string();
                if idx == 0 {
                    active_key_id = kid_clean.clone();
                }
                hmac_keyring.insert(kid_clean, secret.trim().as_bytes().to_vec());
            }
        }

        Self {
            server_addr,
            ch_url,
            ch_db,
            ch_user,
            ch_password,
            active_key_id,
            hmac_keyring,
            token_ttl_secs,
        }
    }
}

// ==========================================
// 2. МОДЕЛИ ДАННЫХ И ТОКЕН С TTL + KEY ROTATION
// ==========================================

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
enum Gender {
    Male,
    Female,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
enum DeviceType {
    Mobile,
    Tablet,
    Desktop,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
enum OS {
    Android,
    IOS,
    Windows,
    MacOS,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DeviceInfo {
    device_type: DeviceType,
    os: OS,
    model: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct GeoLocation {
    region: String,
    city: String,
    district: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct User {
    id: u64,
    age: u8,
    gender: Gender,
    interests: HashSet<String>,
    geo: GeoLocation,
    device: DeviceInfo,
    installed_apps: HashSet<String>,
    subscribed_products: HashSet<String>,
    upcoming_events: HashSet<String>,
    remarketing_pixels: HashSet<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
enum AdCreative {
    StandardBanner { title: String, url: String },
    VideoAd { title: String, video_url: String, is_preroll: bool },
    CarouselAd { cards: Vec<(String, String)> },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
enum CpaActionType {
    Registration,
    Purchase,
    AppInstall,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TargetingRules {
    interests: Option<HashSet<String>>,
    target_city: Option<String>,
    target_district: Option<String>,
    age_range: Option<(u8, u8)>,
    gender: Option<Gender>,
    device_type: Option<DeviceType>,
    os: Option<OS>,
    device_model: Option<String>,
    required_pixel: Option<String>,
    target_event: Option<String>,
    context_topic: Option<String>,
    target_app_interest: Option<String>,
    cross_promo_product: Option<String>,
    lookalike_seed_ids: Option<Vec<u64>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct AdCampaign {
    id: u64,
    name: String,
    creative: AdCreative,
    cpa_goal: CpaActionType,
    cpa_payout: f64,
    budget: f64,
    partner_network_enabled: bool,
    targeting: TargetingRules,
}

#[derive(Debug, Serialize, Deserialize)]
struct BidTokenPayload {
    auction_id: String,
    campaign_id: u64,
    user_id: u64,
    clearing_cpa_price: f64,
    expires_at: u64,
    features: Vec<f64>,
}

fn current_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs()
}

impl BidTokenPayload {
    /// Формат токена: <key_id>.<base64_payload>.<base64_hmac_signature>
    fn sign(&self, config: &AppConfig) -> String {
        let key_id = &config.active_key_id;
        let secret = config
            .hmac_keyring
            .get(key_id)
            .expect("Активный ключ HMAC не найден");

        let json_bytes = serde_json::to_vec(self).unwrap();
        let payload_b64 = URL_SAFE_NO_PAD.encode(&json_bytes);
        let signing_input = format!("{}.{}", key_id, payload_b64);

        let mut mac = HmacSha256::new_from_slice(secret).unwrap();
        mac.update(signing_input.as_bytes());
        let sig_b64 = URL_SAFE_NO_PAD.encode(mac.finalize().into_bytes());

        format!("{}.{}", signing_input, sig_b64)
    }

    /// Проверяет key_id, подпись HMAC и срок жизни токена (TTL)
    fn verify_and_decode(token: &str, config: &AppConfig) -> Result<Self, &'static str> {
        let parts: Vec<&str> = token.split('.').collect();
        if parts.len() != 3 {
            return Err("Некорректный формат токена (ожидается key_id.payload.signature)");
        }

        let (key_id, payload_b64, sig_b64) = (parts[0], parts[1], parts[2]);

        let secret = config
            .hmac_keyring
            .get(key_id)
            .ok_or("Неизвестный или отозванный идентификатор ключа (key_id)")?;

        let sig_bytes = URL_SAFE_NO_PAD
            .decode(sig_b64)
            .map_err(|_| "Ошибка декодирования подписи")?;

        let signing_input = format!("{}.{}", key_id, payload_b64);
        let mut mac = HmacSha256::new_from_slice(secret).unwrap();
        mac.update(signing_input.as_bytes());
        mac.verify_slice(&sig_bytes)
            .map_err(|_| "Неверная криптографическая подпись HMAC")?;

        let payload_bytes = URL_SAFE_NO_PAD
            .decode(payload_b64)
            .map_err(|_| "Ошибка декодирования payload")?;

        let payload: Self =
            serde_json::from_slice(&payload_bytes).map_err(|_| "Ошибка JSON в токене")?;

        if current_unix_secs() > payload.expires_at {
            return Err("Срок действия bid_token истек (TTL expired)");
        }

        Ok(payload)
    }
}

// ==========================================
// 3. CLICKHOUSE CLIENT И MERGETREE СХЕМА
// ==========================================

#[derive(Row, Serialize, Deserialize, Debug)]
struct AuctionLogRow {
    event_time: u32,
    event_type: String,
    auction_id: String,
    campaign_id: u64,
    user_id: u64,
    ecpm: f64,
    cpa_price: f64,
    partner_network: String,
}

async fn init_clickhouse_schema(config: &AppConfig) -> Result<Client, clickhouse::error::Error> {
    let client = Client::default()
        .with_url(&config.ch_url)
        .with_user(&config.ch_user)
        .with_password(&config.ch_password);

    let create_db_sql = format!("CREATE DATABASE IF NOT EXISTS {}", config.ch_db);
    client.query(&create_db_sql).execute().await?;

    let db_client = client.with_database(&config.ch_db);

    let create_table_sql = r#"
        CREATE TABLE IF NOT EXISTS auction_events (
            event_time DateTime,
            event_type LowCardinality(String),
            auction_id String,
            campaign_id UInt64,
            user_id UInt64,
            ecpm Float64,
            cpa_price Float64,
            partner_network LowCardinality(String)
        ) ENGINE = MergeTree()
        PARTITION BY toYYYYMM(event_time)
        ORDER BY (campaign_id, event_time, auction_id)
    "#;

    db_client.query(create_table_sql).execute().await?;
    println!(
        "[ClickHouse] База '{}' и таблица MergeTree 'auction_events' готовы.",
        config.ch_db
    );
    Ok(db_client)
}

async fn start_clickhouse_worker(client: Option<Client>, mut rx: mpsc::Receiver<AuctionLogRow>) {
    let mut batch: Vec<AuctionLogRow> = Vec::with_capacity(500);
    let mut interval = tokio::time::interval(tokio::time::Duration::from_secs(1));

    loop {
        tokio::select! {
            Some(row) = rx.recv() => {
                batch.push(row);
                if batch.len() >= 500 {
                    flush_to_clickhouse(&client, &mut batch).await;
                }
            }
            _ = interval.tick() => {
                if !batch.is_empty() {
                    flush_to_clickhouse(&client, &mut batch).await;
                }
            }
        }
    }
}

async fn flush_to_clickhouse(client: &Option<Client>, batch: &mut Vec<AuctionLogRow>) {
    if let Some(ref ch) = client {
        match ch.insert("auction_events") {
            Ok(mut insert) => {
                for row in batch.iter() {
                    let _ = insert.write(row).await;
                }
                if let Err(e) = insert.end().await {
                    eprintln!("[ClickHouse Error] Ошибка вставки батча: {:?}", e);
                }
            }
            Err(e) => eprintln!("[ClickHouse Error] Не удалось создать inserter: {:?}", e),
        }
    }
    batch.clear();
}

// ==========================================
// 4. ОНЛАЙН-ОБУЧЕНИЕ (FTRL) И ВЗВЕШЕННЫЙ K-NN
// ==========================================

#[derive(Debug, Clone)]
struct FtrlModel {
    alpha: f64,
    beta: f64,
    l1: f64,
    l2: f64,
    z: Vec<f64>,
    n: Vec<f64>,
}

impl FtrlModel {
    fn new(dim: usize, alpha: f64, beta: f64, l1: f64, l2: f64) -> Self {
        Self {
            alpha,
            beta,
            l1,
            l2,
            z: vec![0.0; dim],
            n: vec![0.0; dim],
        }
    }

    fn compute_weights(&self) -> Vec<f64> {
        let mut w = vec![0.0; self.z.len()];
        for i in 0..self.z.len() {
            if self.z[i].abs() <= self.l1 {
                w[i] = 0.0;
            } else {
                let sign = if self.z[i] < 0.0 { -1.0 } else { 1.0 };
                let denom = (self.beta + self.n[i].sqrt()) / self.alpha + self.l2;
                w[i] = -(self.z[i] - sign * self.l1) / denom;
            }
        }
        w
    }

    fn predict(&self, x: &[f64]) -> f64 {
        let w = self.compute_weights();
        let wx: f64 = w.iter().zip(x.iter()).map(|(wi, xi)| wi * xi).sum();
        1.0 / (1.0 + (-wx.clamp(-35.0, 35.0)).exp())
    }

    fn update(&mut self, x: &[f64], y: f64) {
        let p = self.predict(x);
        let w = self.compute_weights();
        let g = p - y;

        for i in 0..x.len() {
            if x[i] == 0.0 {
                continue;
            }
            let gi = g * x[i];
            let sigma = ((self.n[i] + gi * gi).sqrt() - self.n[i].sqrt()) / self.alpha;
            self.z[i] += gi - sigma * w[i];
            self.n[i] += gi * gi;
        }
    }
}

struct CampaignRuntimeState {
    campaign: AdCampaign,
    spent_cents: AtomicU64,
    ctr_model: FtrlModel,
    cr_model: FtrlModel,
}

struct FeatureWeights {
    age: f64,
    gender: f64,
    interest: f64,
}

struct LookAlikeEngine {
    all_interests: Vec<String>,
    weights: FeatureWeights,
}

impl LookAlikeEngine {
    fn new(users: &[User], weights: FeatureWeights) -> Self {
        let mut unique_interests = HashSet::new();
        for user in users {
            for interest in &user.interests {
                unique_interests.insert(interest.clone());
            }
        }
        let mut all_interests: Vec<String> = unique_interests.into_iter().collect();
        all_interests.sort();
        Self { all_interests, weights }
    }

    fn vectorize_user(&self, user: &User) -> Vec<f64> {
        let mut features = Vec::with_capacity(2 + self.all_interests.len());
        features.push((user.age as f64 / 100.0) * self.weights.age);
        features.push(
            match user.gender {
                Gender::Male => 0.0,
                Gender::Female => 1.0,
            } * self.weights.gender,
        );
        for interest in &self.all_interests {
            features.push(if user.interests.contains(interest) {
                self.weights.interest
            } else {
                0.0
            });
        }
        features
    }

    fn find_lookalike_audience(&self, all_users: &[User], seed_user_ids: &[u64]) -> HashSet<u64> {
        let seed_set: HashSet<u64> = seed_user_ids.iter().copied().collect();
        let mut x_data: Vec<Vec<f64>> = Vec::new();
        let mut y_labels: Vec<i32> = Vec::new();

        let seed_interests: HashSet<String> = all_users
            .iter()
            .filter(|u| seed_set.contains(&u.id))
            .flat_map(|u| u.interests.clone())
            .collect();

        for user in all_users {
            if seed_set.contains(&user.id) {
                x_data.push(self.vectorize_user(user));
                y_labels.push(1);
            } else if user.interests.is_disjoint(&seed_interests) {
                x_data.push(self.vectorize_user(user));
                y_labels.push(0);
            }
        }

        if x_data.len() < 2 || !y_labels.contains(&1) || !y_labels.contains(&0) {
            return HashSet::new();
        }

        let x_matrix = DenseMatrix::from_2d_vec(&x_data);
        let knn = KNNClassifier::fit(&x_matrix, &y_labels, Default::default()).unwrap();

        let mut lookalike_ids = HashSet::new();
        for user in all_users {
            if seed_set.contains(&user.id) {
                continue;
            }
            let pred_matrix = DenseMatrix::from_2d_vec(&vec![self.vectorize_user(user)]);
            let prediction = knn.predict(&pred_matrix).unwrap();
            if prediction.first() == Some(&1) {
                lookalike_ids.insert(user.id);
            }
        }
        lookalike_ids
    }
}

// ==========================================
// 5. LOCK-FREE ЯДРО ПЛАТФОРМЫ RUTARGET
// ==========================================

struct RuTargetEngine {
    config: AppConfig,
    users: DashMap<u64, User>,
    campaigns: DashMap<u64, CampaignRuntimeState>,
    lookalike_cache: DashMap<u64, HashSet<u64>>,
    ml_engine: LookAlikeEngine,
    analytics_tx: mpsc::Sender<AuctionLogRow>,
    processed_auctions: DashMap<String, ()>,
}

impl RuTargetEngine {
    fn new(
        config: AppConfig,
        users_list: Vec<User>,
        analytics_tx: mpsc::Sender<AuctionLogRow>,
    ) -> Self {
        let weights = FeatureWeights {
            age: 0.5,
            gender: 1.0,
            interest: 3.0,
        };
        let ml_engine = LookAlikeEngine::new(&users_list, weights);
        let users = DashMap::new();
        for u in users_list {
            users.insert(u.id, u);
        }

        Self {
            config,
            users,
            campaigns: DashMap::new(),
            lookalike_cache: DashMap::new(),
            ml_engine,
            analytics_tx,
            processed_auctions: DashMap::new(),
        }
    }

    fn add_campaign(&self, campaign: AdCampaign) {
        if let Some(ref seed_ids) = campaign.targeting.lookalike_seed_ids {
            let all_users: Vec<User> = self.users.iter().map(|r| r.value().clone()).collect();
            let lal_users = self.ml_engine.find_lookalike_audience(&all_users, seed_ids);
            self.lookalike_cache.insert(campaign.id, lal_users);
        }

        let mut ctr_model = FtrlModel::new(6, 0.15, 1.0, 0.01, 0.1);
        let mut cr_model = FtrlModel::new(6, 0.15, 1.0, 0.01, 0.1);
        ctr_model.z[0] = 3.89;
        cr_model.z[0] = 2.94;

        let id = campaign.id;
        self.campaigns.insert(
            id,
            CampaignRuntimeState {
                campaign,
                spent_cents: AtomicU64::new(0),
                ctr_model,
                cr_model,
            },
        );
    }

    fn extract_ftrl_features(user: &User, campaign: &AdCampaign, req: &BidRequest) -> Vec<f64> {
        vec![
            1.0,
            user.age as f64 / 100.0,
            if user.gender == Gender::Female { 1.0 } else { 0.0 },
            if user.device.device_type == DeviceType::Mobile { 1.0 } else { 0.0 },
            if user.interests.contains(&req.page_topic) { 1.0 } else { 0.0 },
            match campaign.creative {
                AdCreative::VideoAd { is_preroll: true, .. } => 1.0,
                _ => 0.0,
            },
        ]
    }

    fn match_targeting(&self, user: &User, state: &CampaignRuntimeState, req: &BidRequest) -> bool {
        let c = &state.campaign;
        let t = &c.targeting;

        let spent_rub = state.spent_cents.load(Ordering::Relaxed) as f64 / 100.0;
        if spent_rub + c.cpa_payout > c.budget {
            return false;
        }
        if req.partner_network.is_some() && !c.partner_network_enabled {
            return false;
        }
        if let Some(ref req_interests) = t.interests {
            if user.interests.is_disjoint(req_interests) {
                return false;
            }
        }
        if let Some(ref city) = t.target_city {
            if &user.geo.city != city {
                return false;
            }
        }
        if let Some(ref district) = t.target_district {
            if &user.geo.district != district {
                return false;
            }
        }
        if let Some((min_age, max_age)) = t.age_range {
            if user.age < min_age || user.age > max_age {
                return false;
            }
        }
        if let Some(ref gender) = t.gender {
            if &user.gender != gender {
                return false;
            }
        }
        if let Some(ref dev_type) = t.device_type {
            if &user.device.device_type != dev_type {
                return false;
            }
        }
        if let Some(ref os) = t.os {
            if &user.device.os != os {
                return false;
            }
        }
        if let Some(ref model) = t.device_model {
            if &user.device.model != model {
                return false;
            }
        }
        if let Some(ref pixel) = t.required_pixel {
            if !user.remarketing_pixels.contains(pixel) {
                return false;
            }
        }
        if let Some(ref event) = t.target_event {
            if !user.upcoming_events.contains(event) {
                return false;
            }
        }
        if let Some(ref topic) = t.context_topic {
            if &req.page_topic != topic {
                return false;
            }
        }
        if let Some(ref app) = t.target_app_interest {
            if !user.installed_apps.contains(app) {
                return false;
            }
        }
        if let Some(ref product) = t.cross_promo_product {
            if !user.subscribed_products.contains(product) {
                return false;
            }
        }
        if t.lookalike_seed_ids.is_some() {
            if let Some(lal_set) = self.lookalike_cache.get(&c.id) {
                if !lal_set.contains(&user.id) {
                    return false;
                }
            } else {
                return false;
            }
        }
        true
    }
}

// ==========================================
// 6. HTTP ОБРАБОТЧИКИ ACTIX-WEB
// ==========================================

#[derive(Deserialize)]
struct BidRequest {
    user_id: u64,
    page_topic: String,
    partner_network: Option<String>,
    floor_ecpm: f64,
}

#[derive(Serialize)]
struct BidResponse {
    auction_id: String,
    bid_token: String,
    campaign_id: u64,
    campaign_name: String,
    creative: AdCreative,
    predicted_ctr: f64,
    predicted_cr: f64,
    calculated_ecpm: f64,
    clearing_cpa_price: f64,
}

#[derive(Deserialize)]
struct ClickTrackingRequest {
    bid_token: String,
}

#[derive(Deserialize)]
struct CpaPostbackRequest {
    bid_token: String,
    action: CpaActionType,
    partner_network: Option<String>,
}

type SharedEngine = web::Data<Arc<RuTargetEngine>>;

#[post("/api/v1/rtb/bid")]
async fn handle_bid(engine: SharedEngine, req: web::Json<BidRequest>) -> impl Responder {
    let user = match engine.users.get(&req.user_id) {
        Some(u) => u.clone(),
        None => return HttpResponse::NotFound().finish(),
    };

    struct Candidate {
        campaign_id: u64,
        campaign_name: String,
        creative: AdCreative,
        cpa_payout: f64,
        pctr: f64,
        pcr: f64,
        ecpm: f64,
        features: Vec<f64>,
    }

    let mut candidates = Vec::new();

    for entry in engine.campaigns.iter() {
        let state = entry.value();
        if engine.match_targeting(&user, state, &req) {
            let features = RuTargetEngine::extract_ftrl_features(&user, &state.campaign, &req);
            let pctr = state.ctr_model.predict(&features);
            let pcr = state.cr_model.predict(&features);
            let ecpm = state.campaign.cpa_payout * pctr * pcr * 1000.0;

            if ecpm >= req.floor_ecpm {
                candidates.push(Candidate {
                    campaign_id: state.campaign.id,
                    campaign_name: state.campaign.name.clone(),
                    creative: state.campaign.creative.clone(),
                    cpa_payout: state.campaign.cpa_payout,
                    pctr,
                    pcr,
                    ecpm,
                    features,
                });
            }
        }
    }

    if candidates.is_empty() {
        return HttpResponse::NoContent().finish();
    }

    candidates.sort_by(|a, b| b.ecpm.partial_cmp(&a.ecpm).unwrap());
    let winner = &candidates[0];

    let second_ecpm = if candidates.len() > 1 {
        candidates[1].ecpm + 0.01
    } else {
        req.floor_ecpm
    };

    let clearing_cpa = ((second_ecpm / (winner.pctr * winner.pcr * 1000.0))
        .min(winner.cpa_payout)
        * 100.0)
        .round()
        / 100.0;

    let auction_id = Uuid::new_v4().to_string();
    let expires_at = current_unix_secs() + engine.config.token_ttl_secs;

    let token_payload = BidTokenPayload {
        auction_id: auction_id.clone(),
        campaign_id: winner.campaign_id,
        user_id: user.id,
        clearing_cpa_price: clearing_cpa,
        expires_at,
        features: winner.features.clone(),
    };
    let bid_token = token_payload.sign(&engine.config);

    if let Some(mut state) = engine.campaigns.get_mut(&winner.campaign_id) {
        state.ctr_model.update(&winner.features, 0.0);
        state.cr_model.update(&winner.features, 0.0);
    }

    let _ = engine.analytics_tx.try_send(AuctionLogRow {
        event_time: current_unix_secs() as u32,
        event_type: "impression".into(),
        auction_id: auction_id.clone(),
        campaign_id: winner.campaign_id,
        user_id: user.id,
        ecpm: winner.ecpm,
        cpa_price: clearing_cpa,
        partner_network: req.partner_network.clone().unwrap_or_else(|| "direct".into()),
    });

    HttpResponse::Ok().json(BidResponse {
        auction_id,
        bid_token,
        campaign_id: winner.campaign_id,
        campaign_name: winner.campaign_name.clone(),
        creative: winner.creative.clone(),
        predicted_ctr: (winner.pctr * 10000.0).round() / 10000.0,
        predicted_cr: (winner.pcr * 10000.0).round() / 10000.0,
        calculated_ecpm: (winner.ecpm * 100.0).round() / 100.0,
        clearing_cpa_price: clearing_cpa,
    })
}

#[post("/api/v1/rtb/click")]
async fn handle_click(engine: SharedEngine, req: web::Json<ClickTrackingRequest>) -> impl Responder {
    let payload = match BidTokenPayload::verify_and_decode(&req.bid_token, &engine.config) {
        Ok(p) => p,
        Err(err) => return HttpResponse::Unauthorized().json(serde_json::json!({ "error": err })),
    };

    if let Some(mut state) = engine.campaigns.get_mut(&payload.campaign_id) {
        state.ctr_model.update(&payload.features, 1.0);
    }

    let _ = engine.analytics_tx.try_send(AuctionLogRow {
        event_time: current_unix_secs() as u32,
        event_type: "click".into(),
        auction_id: payload.auction_id,
        campaign_id: payload.campaign_id,
        user_id: payload.user_id,
        ecpm: 0.0,
        cpa_price: payload.clearing_cpa_price,
        partner_network: "direct".into(),
    });

    HttpResponse::Ok().json(serde_json::json!({ "status": "click_recorded" }))
}

#[post("/api/v1/cpa/postback")]
async fn handle_cpa_postback(
    engine: SharedEngine,
    req: web::Json<CpaPostbackRequest>,
) -> impl Responder {
    let payload = match BidTokenPayload::verify_and_decode(&req.bid_token, &engine.config) {
        Ok(p) => p,
        Err(err) => return HttpResponse::Unauthorized().json(serde_json::json!({ "error": err })),
    };

    if engine
        .processed_auctions
        .insert(payload.auction_id.clone(), ())
        .is_some()
    {
        return HttpResponse::Conflict()
            .json(serde_json::json!({ "error": "Аукцион уже оплачен" }));
    }

    if let Some(mut state) = engine.campaigns.get_mut(&payload.campaign_id) {
        if state.campaign.cpa_goal != req.action {
            return HttpResponse::BadRequest()
                .json(serde_json::json!({ "error": "Несоответствие цели CPA" }));
        }

        let charge_cents = (payload.clearing_cpa_price * 100.0).round() as u64;
        let budget_cents = (state.campaign.budget * 100.0).round() as u64;

        let prev_spent = state.spent_cents.fetch_add(charge_cents, Ordering::SeqCst);
        if prev_spent + charge_cents > budget_cents {
            state.spent_cents.fetch_sub(charge_cents, Ordering::SeqCst);
            return HttpResponse::PaymentRequired()
                .json(serde_json::json!({ "error": "Бюджет кампании исчерпан" }));
        }

        state.cr_model.update(&payload.features, 1.0);

        let _ = engine.analytics_tx.try_send(AuctionLogRow {
            event_time: current_unix_secs() as u32,
            event_type: "conversion".into(),
            auction_id: payload.auction_id.clone(),
            campaign_id: payload.campaign_id,
            user_id: payload.user_id,
            ecpm: 0.0,
            cpa_price: payload.clearing_cpa_price,
            partner_network: req.partner_network.clone().unwrap_or_else(|| "direct".into()),
        });

        return HttpResponse::Ok().json(serde_json::json!({
            "status": "conversion_accepted",
            "auction_id": payload.auction_id,
            "charged_cpa_rub": payload.clearing_cpa_price
        }));
    }

    HttpResponse::NotFound().json(serde_json::json!({ "error": "Кампания не найдена" }))
}

#[get("/api/v1/health")]
async fn health_check() -> impl Responder {
    HttpResponse::Ok().json(serde_json::json!({ "status": "ok" }))
}

// ==========================================
// 7. ЗАПУСК СЕРВЕРА
// ==========================================

#[actix_web::main]
async fn main() -> std::io::Result<()> {
    let config = AppConfig::from_env();
    let bind_addr = config.server_addr.clone();

    let ch_client = match init_clickhouse_schema(&config).await {
        Ok(client) => Some(client),
        Err(e) => {
            eprintln!("[Warning] ClickHouse недоступен ({}). Логирование в БД отключено.", e);
            None
        }
    };

    let (tx, rx) = mpsc::channel::<AuctionLogRow>(200_000);
    tokio::spawn(start_clickhouse_worker(ch_client, rx));

    let users = vec![
        User {
            id: 1,
            age: 34,
            gender: Gender::Male,
            interests: HashSet::from(["авто".into(), "путешествия".into()]),
            geo: GeoLocation { region: "Москва".into(), city: "Москва".into(), district: "ЦАО".into() },
            device: DeviceInfo { device_type: DeviceType::Mobile, os: OS::IOS, model: "iPhone 15".into() },
            installed_apps: HashSet::from(["NavigatorApp".into()]),
            subscribed_products: HashSet::from(["RuMail".into()]),
            upcoming_events: HashSet::from(["поездка".into()]),
            remarketing_pixels: HashSet::from(["auto_dealer".into()]),
        },
        User {
            id: 2,
            age: 48,
            gender: Gender::Male,
            interests: HashSet::from(["авто".into(), "путешествия".into()]),
            geo: GeoLocation { region: "Москва".into(), city: "Москва".into(), district: "ЗАО".into() },
            device: DeviceInfo { device_type: DeviceType::Mobile, os: OS::Android, model: "Pixel 8".into() },
            installed_apps: HashSet::from(["NavigatorApp".into()]),
            subscribed_products: HashSet::new(),
            upcoming_events: HashSet::from(["поездка".into()]),
            remarketing_pixels: HashSet::new(),
        },
    ];

    let engine = Arc::new(RuTargetEngine::new(config, users, tx));

    engine.add_campaign(AdCampaign {
        id: 101,
        name: "АвтоКредит Премиум (Look-alike + Видео)".into(),
        creative: AdCreative::VideoAd {
            title: "Новый внедорожник в кредит 0.1%".into(),
            video_url: "https://cdn.rutarget.ru/auto_v1.mp4".into(),
            is_preroll: true,
        },
        cpa_goal: CpaActionType::Registration,
        cpa_payout: 1200.0,
        budget: 50_000_000.0,
        partner_network_enabled: true,
        targeting: TargetingRules {
            interests: Some(HashSet::from(["авто".into()])),
            target_city: Some("Москва".into()),
            target_district: None,
            age_range: Some((25, 55)),
            gender: Some(Gender::Male),
            device_type: Some(DeviceType::Mobile),
            os: None,
            device_model: None,
            required_pixel: None,
            target_event: Some("поездка".into()),
            context_topic: Some("путешествия".into()),
            target_app_interest: None,
            cross_promo_product: None,
            lookalike_seed_ids: Some(vec![1]),
        },
    });

    println!(
        "Сервер RuTarget RTB запущен на http://{} (Активный ключ HMAC: '{}')",
        bind_addr, engine.config.active_key_id
    );

    HttpServer::new(move || {
        App::new()
            .app_data(web::Data::new(engine.clone()))
            .service(handle_bid)
            .service(handle_click)
            .service(handle_cpa_postback)
            .service(health_check)
    })
    .bind(&bind_addr)?
    .run()
    .await
}
