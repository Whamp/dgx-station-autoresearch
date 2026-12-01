use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use d1_decision::cuda::enforce_rtx2000_env;
use d1_decision::engine::{
    DecisionBackend, DecisionService, MockDecisionBackend, Rtx2000Engine, build_decision_response,
    resolve_model_dir,
};
use d1_decision::prompt::{D1Tokenizer, PreparedDecision, QuestionSpec};
use d1_decision::server::{AppState, MAX_CONCURRENT_DECISIONS, build_router};
use indexmap::IndexMap;
use serde::Deserialize;
use serde_json::{Value, json};
use tower::ServiceExt;

#[derive(Debug, Deserialize)]
struct RefFixture {
    cases: Vec<RefCase>,
}

#[derive(Debug, Deserialize)]
struct RefCase {
    name: String,
    state: Option<Value>,
    questions: IndexMap<String, QuestionSpec>,
    trunk_ids: Vec<i32>,
    branch_ids: Vec<Vec<i32>>,
    readout_groups: IndexMap<String, Vec<Vec<usize>>>,
    raw_probs: IndexMap<String, Vec<f64>>,
    result: Value,
}

fn load_fixture() -> RefFixture {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/d1_reference.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read fixture {}: {e}", path.display()));
    serde_json::from_str(&text).expect("parse d1_reference.json")
}

#[test]
fn cpu_prompt_and_readout_match_reference() {
    let model_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/d1-3b")
        .canonicalize()
        .expect("resolve ../../models/d1-3b");
    let tok = D1Tokenizer::from_model_dir(&model_dir).expect("load tokenizer");
    let fixture = load_fixture();

    for case in &fixture.cases {
        let prep = PreparedDecision::prepare(&tok, &case.state, &case.questions)
            .unwrap_or_else(|e| panic!("prepare failed for {}: {e}", case.name));
        assert_eq!(
            prep.trunk_ids, case.trunk_ids,
            "trunk_ids mismatch for {}",
            case.name
        );
        assert_eq!(
            prep.branch_ids, case.branch_ids,
            "branch_ids mismatch for {}",
            case.name
        );
        for (idx, name) in prep.question_names.iter().enumerate() {
            let expected_groups = &case.readout_groups[name];
            assert_eq!(
                &prep.readout_groups[idx], expected_groups,
                "readout_groups mismatch for {}::{name}",
                case.name
            );
        }
        let expected_tokens = case.result["usage"]["input_tokens"].as_u64().unwrap() as usize;
        assert_eq!(
            prep.input_tokens, expected_tokens,
            "input_tokens mismatch for {}",
            case.name
        );
    }
}

#[tokio::test]
async fn cpu_http_api_routes_and_validation() {
    let model_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/d1-3b")
        .canonicalize()
        .expect("resolve ../../models/d1-3b");
    let tok = Arc::new(D1Tokenizer::from_model_dir(&model_dir).expect("load tokenizer"));
    let service = DecisionService {
        tokenizer: tok,
        backend: Arc::new(MockDecisionBackend),
        model_id: "LiquidAI/d1-3B".to_string(),
        served_models: vec!["LiquidAI/d1-3B".to_string(), "d1-3b".to_string()],
    };
    let state = AppState::new(service, MAX_CONCURRENT_DECISIONS);
    let app = build_router(state);

    // 1. GET /health
    let resp = app
        .clone()
        .oneshot(Request::get("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // 2. GET /v1/models and /v1/models/d1-3b and /v1/models/nope
    let resp = app
        .clone()
        .oneshot(Request::get("/v1/models").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let resp = app
        .clone()
        .oneshot(Request::get("/v1/models/d1-3b").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let resp = app
        .clone()
        .oneshot(Request::get("/v1/models/nope").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);

    // 3. POST /v1/decisions (valid)
    let payload = json!({
        "state": "I was charged twice this month.",
        "questions": {
            "refund": {"type": "noul", "instructions": "Is this a refund request?"},
            "team": {
                "type": "choice",
                "instructions": "Which team?",
                "criteria": {"billing": "Charges", "tech": "Bugs"}
            }
        }
    });
    let resp = app
        .clone()
        .oneshot(
            Request::post("/v1/decisions")
                .header("content-type", "application/json")
                .body(Body::from(payload.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // 4. POST /v1/decisions with images -> 400 images_not_supported
    let img_payload = json!({
        "state": null,
        "images": ["data:image/jpeg;base64,AAAA"],
        "questions": {"q": {"type": "noul", "instructions": "Test?"}}
    });
    let resp = app
        .clone()
        .oneshot(
            Request::post("/v1/decisions")
                .header("content-type", "application/json")
                .body(Body::from(img_payload.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

    // 5. POST /v1/decisions with >32768 tokens -> 400 context_length_exceeded
    let huge_state = "token ".repeat(35_000);
    let huge_payload = json!({
        "state": huge_state,
        "questions": {"q": {"type": "noul", "instructions": "Too long?"}}
    });
    let resp = app
        .clone()
        .oneshot(
            Request::post("/v1/decisions")
                .header("content-type", "application/json")
                .body(Body::from(huge_payload.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

    // 6. GET /metrics
    let resp = app
        .oneshot(Request::get("/metrics").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
}

#[test]
fn rtx2000_numerical_parity_and_bench() {
    // Run from repo root so ./models/d1-3b resolves via the fixed symlink contract.
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    std::env::set_current_dir(&repo_root).expect("chdir to repo root");
    enforce_rtx2000_env().expect("enforce RTX 2000 env");

    let model_dir = resolve_model_dir().expect("resolve ./models/d1-3b");
    let tok = D1Tokenizer::from_model_dir(&model_dir).expect("load tokenizer");
    let engine = Rtx2000Engine::load_from_dir(&model_dir).expect("load RTX 2000 engine");
    let fixture = load_fixture();

    println!(
        "[rtx2000] loaded in {:.2}s | vram_used={:.1} MiB",
        engine.load_seconds, engine.vram_used_mib
    );

    let mut max_abs_diff = 0.0f64;
    for case in &fixture.cases {
        let prep = PreparedDecision::prepare(&tok, &case.state, &case.questions).unwrap();
        let probs = engine.eval_prepared(&prep).unwrap();
        let resp = build_decision_response(&prep, &probs);

        for (idx, name) in prep.question_names.iter().enumerate() {
            let ref_p = &case.raw_probs[name];
            let got_p = &probs[idx];
            assert_eq!(got_p.len(), ref_p.len());
            for (&g, &r) in got_p.iter().zip(ref_p.iter()) {
                let d = (g - r).abs();
                if d > max_abs_diff {
                    max_abs_diff = d;
                }
                assert!(
                    d < 0.03,
                    "prob mismatch for {}::{name}: got={got_p:?} ref={ref_p:?} (diff={d:.5})",
                    case.name
                );
            }
            // Check argmax / choice agreement
            if let Some(ref_choice) = case.result["answers"][name]["choice"].as_str() {
                let got_choice = resp["answers"][name]["choice"].as_str().unwrap();
                assert_eq!(
                    got_choice, ref_choice,
                    "choice mismatch for {}::{name}: got={got_choice} ref={ref_choice}",
                    case.name
                );
            }
            if let Some(ref_noul) = case.result["answers"][name]["noul"].as_f64() {
                let got_noul = resp["answers"][name]["noul"].as_f64().unwrap();
                assert_eq!(
                    got_noul >= 0.5,
                    ref_noul >= 0.5,
                    "noul polarity mismatch for {}::{name}: got={got_noul} ref={ref_noul}",
                    case.name
                );
            }
        }
        println!("[rtx2000] PASS {:<34} tokens={:<5} max_diff_so_far={:.5}", case.name, prep.input_tokens, max_abs_diff);
    }

    // Warm latency benchmark on RTX PRO 2000 Blackwell
    for bench_idx in [0usize, 1, 5] {
        let case = &fixture.cases[bench_idx];
        let prep = PreparedDecision::prepare(&tok, &case.state, &case.questions).unwrap();
        for _ in 0..3 {
            let _ = engine.eval_prepared(&prep).unwrap();
        }
        let iters = if bench_idx == 5 { 10 } else { 20 };
        let mut times_ms = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            let _ = engine.eval_prepared(&prep).unwrap();
            times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p50 = times_ms[times_ms.len() / 2];
        let min = times_ms[0];
        let tok_s = (prep.input_tokens as f64) / (p50 / 1000.0);
        println!(
            "[rtx2000] BENCH {:<32} tokens={:<5} p50={:.3} ms min={:.3} ms ({:.0} tok/s)",
            case.name, prep.input_tokens, p50, min, tok_s
        );
    }
    println!("[rtx2000] ALL 6 REFERENCE CASES PASSED | global_max_abs_prob_diff={:.5}", max_abs_diff);
}
