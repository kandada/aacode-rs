// Copyright (c) 2026 xiefujin <490021684@qq.com>
// Licensed under GPL-3.0, see LICENSE file for full license terms.

//! Shared Python/Rust read_image contract vectors.

use aacode_rs::agent::prompts::SYSTEM_PROMPT_FOR_MAIN_AGENT;
use aacode_rs::config::ModelConfig;
use aacode_rs::tools::multimodal::ReadImageTool;
use aacode_rs::tools::Tool;
use serde_json::Value;
use std::sync::atomic::AtomicBool;

fn vectors() -> Value {
    serde_json::from_str(include_str!("fixtures/read_image_vectors.json")).unwrap()
}

fn tmp_dir() -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!(
        "aacode_ri_fixture_{}_{}",
        std::process::id(),
        uuid::Uuid::new_v4().simple()
    ));
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[tokio::test]
async fn rust_read_image_schema_and_errors_match_shared_fixture() {
    let v = vectors();
    let dir = tmp_dir();
    let attach = dir.join("attachments");
    std::fs::create_dir_all(&attach).unwrap();
    std::fs::write(attach.join("pic.png"), b"fake").unwrap();
    std::fs::write(attach.join("empty.png"), b"").unwrap();
    std::fs::write(attach.join("big.png"), vec![b'x'; 2048]).unwrap();
    std::fs::write(attach.join("x.txt"), b"text").unwrap();

    let vision = ReadImageTool {
        project_path: dir.clone(),
        main_model: ModelConfig {
            multimodal: true,
            ..Default::default()
        },
    };
    let schema = vision.schema();
    assert_eq!(schema.name, v["tool"]["name"].as_str().unwrap());
    assert_eq!(
        schema.description,
        v["tool"]["description"].as_str().unwrap()
    );
    assert_eq!(schema.parameters.len(), 1);
    let p = &schema.parameters[0];
    assert_eq!(p.name, v["tool"]["parameter"]["name"].as_str().unwrap());
    assert_eq!(
        p.description,
        v["tool"]["parameter"]["description"].as_str().unwrap()
    );
    assert_eq!(
        p.required,
        v["tool"]["parameter"]["required"].as_bool().unwrap()
    );
    let aliases: Vec<&str> = v["tool"]["parameter"]["aliases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_str().unwrap())
        .collect();
    assert_eq!(p.aliases, aliases.as_slice());
    assert!(SYSTEM_PROMPT_FOR_MAIN_AGENT.contains(v["prompt_line"].as_str().unwrap()));

    let cancel = AtomicBool::new(false);
    let errors = &v["errors"];
    assert_eq!(
        vision.call(&serde_json::json!({}), &cancel).await.unwrap(),
        errors["missing_path"].as_str().unwrap()
    );
    assert_eq!(
        vision
            .call(
                &serde_json::json!({"image_path": "attachments/nope.png"}),
                &cancel
            )
            .await
            .unwrap(),
        errors["missing_file"]
            .as_str()
            .unwrap()
            .replace("{path}", "attachments/nope.png")
    );
    assert_eq!(
        vision
            .call(
                &serde_json::json!({"image_path": "attachments/empty.png"}),
                &cancel
            )
            .await
            .unwrap(),
        errors["empty_file"].as_str().unwrap()
    );
    assert_eq!(
        vision
            .call(
                &serde_json::json!({"image_path": "attachments/x.txt"}),
                &cancel
            )
            .await
            .unwrap(),
        errors["unsupported_format"].as_str().unwrap()
    );
    std::fs::write(attach.join("a[b].png"), b"fake").unwrap();
    assert_eq!(
        vision
            .call(
                &serde_json::json!({"image_path": "attachments/a[b].png"}),
                &cancel
            )
            .await
            .unwrap(),
        errors["unsupported_path_chars"].as_str().unwrap()
    );
    assert_eq!(
        vision
            .call(
                &serde_json::json!({"image_path": "attachments/pic.png"}),
                &cancel
            )
            .await
            .unwrap(),
        v["marker"]
            .as_str()
            .unwrap()
            .replace("{path}", "attachments/pic.png")
    );

    let text_only = ReadImageTool {
        project_path: dir.clone(),
        main_model: ModelConfig {
            multimodal: false,
            ..Default::default()
        },
    };
    assert_eq!(
        text_only
            .call(
                &serde_json::json!({"image_path": "attachments/pic.png"}),
                &cancel
            )
            .await
            .unwrap(),
        errors["unsupported_model"].as_str().unwrap()
    );

    let outside = dir
        .parent()
        .unwrap()
        .join(format!("outside_ri_{}.png", uuid::Uuid::new_v4().simple()));
    std::fs::write(&outside, b"x").unwrap();
    assert_eq!(
        vision
            .call(
                &serde_json::json!({"image_path": outside.to_str().unwrap()}),
                &cancel
            )
            .await
            .unwrap(),
        errors["outside_project"].as_str().unwrap()
    );

    let limited = ReadImageTool {
        project_path: dir.clone(),
        main_model: ModelConfig {
            multimodal: true,
            max_image_size: Some(1024),
            ..Default::default()
        },
    };
    assert_eq!(
        limited
            .call(
                &serde_json::json!({"image_path": "attachments/big.png"}),
                &cancel
            )
            .await
            .unwrap(),
        errors["too_large"].as_str().unwrap()
    );
}
