use anyhow::Result;
use clap::{Parser, Subcommand};
use rolloutdb_core::{IngestRunRequest, RlExportOptions, RolloutStore, RunFilter};
use rolloutdb_redact::RedactMode;
use rolloutdb_server::{build_router, mcp::run_mcp_stdio, seed::seed_demo_data, AppState};
use std::path::PathBuf;
use std::sync::Arc;
use tracing_subscriber::EnvFilter;

#[derive(Parser)]
#[command(
    name = "rolloutdb",
    version,
    about = "RolloutDB — ClickHouse + DuckDB for AI Agent Trajectories (Merkle-DAG + ATQL + Proxy + MCP + Studio)"
)]
struct Cli {
    /// Path to the RolloutDB SQLite database file
    #[arg(long, global = true, env = "ROLLOUTDB_PATH", default_value = "rolloutdb.db")]
    db: PathBuf,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Start the RolloutDB HTTP API, drop-in LLM proxy, MCP server & Studio UI
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8787)]
        port: u16,
        /// Seed realistic demo trajectories if the database is empty
        #[arg(long)]
        seed: bool,
        #[arg(long, env = "OPENAI_UPSTREAM", default_value = "https://api.openai.com")]
        openai_upstream: String,
        #[arg(long, env = "ANTHROPIC_UPSTREAM", default_value = "https://api.anthropic.com")]
        anthropic_upstream: String,
        /// On-ingest secret & PII redaction mode: off | audit | redact
        #[arg(long, env = "ROLLOUTDB_REDACT", default_value = "audit")]
        redact: String,
        /// Shorthand flag to enforce on-ingest secret & PII redaction (`--redact redact`)
        #[arg(long)]
        redact_pii: bool,
    },
    /// Populate the database with realistic multi-turn SWE/RL trajectories & cache busts
    Seed,
    /// Ingest trajectories from a JSON or JSONL file
    Ingest {
        path: PathBuf,
        /// On-ingest secret & PII redaction mode: off | audit | redact
        #[arg(long, env = "ROLLOUTDB_REDACT", default_value = "audit")]
        redact: String,
        /// Shorthand flag to enforce on-ingest secret & PII redaction
        #[arg(long)]
        redact_pii: bool,
    },
    /// Execute a read-only SQL or ATQL query
    Query {
        query: String,
        #[arg(long)]
        json: bool,
    },
    /// Run a structural SEQ_MATCH pattern across trajectories
    SeqMatch {
        pattern: String,
        #[arg(long, default_value_t = 50)]
        limit: u32,
    },
    /// Run Merkle-DAG KV prompt cache-bust forensics on a run
    Cache { run_id: String },
    /// Diff two trajectories step-by-step using LCS alignment
    Diff { run_a: String, run_b: String },
    /// Pinpoint first divergence between a passing and failing run
    Diverge { pass_id: String, fail_id: String },
    /// Zero-copy CoW fork of a run at step k
    Fork {
        run_id: String,
        #[arg(long)]
        at_step: u32,
        #[arg(long)]
        child_id: Option<String>,
    },
    /// Export trajectories to GRPO JSONL, DPO JSONL, binary .rlpack, or Apache Parquet
    Export {
        #[arg(long, default_value = "grpo")]
        format: String,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        project: Option<String>,
        #[arg(long)]
        dataset: Option<String>,
        #[arg(long)]
        min_reward: Option<f64>,
        #[arg(long)]
        nonzero_variance_only: bool,
        #[arg(long)]
        require_token_ids: bool,
        #[arg(long, default_value_t = 0.2)]
        min_margin: f64,
        #[arg(long)]
        limit: Option<u32>,
    },
    /// Show storage telemetry, Merkle dedup ratio, and fleet cache health
    Stats,
    /// Run the built-in MCP server over stdio (for Claude Code / Cursor / Codex)
    Mcp,
}

fn format_bind_addr(host: &str, port: u16) -> String {
    if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    eprintln!("\nShutting down RolloutDB gracefully...");
}

fn ensure_parent_dir(path: &std::path::Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    Ok(())
}

fn parse_ingest_file(content: &str) -> Result<Vec<IngestRunRequest>> {
    let trimmed = content.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    if trimmed.starts_with('[') {
        return Ok(serde_json::from_str(trimmed)?);
    }
    if trimmed.starts_with('{') {
        // Support pretty-printed single-run JSON objects before falling back to JSONL!
        if let Ok(single) = serde_json::from_str::<IngestRunRequest>(trimmed) {
            return Ok(vec![single]);
        }
    }
    let mut list = Vec::new();
    for (idx, line) in trimmed.lines().enumerate() {
        let l = line.trim();
        if !l.is_empty() {
            let item: IngestRunRequest = serde_json::from_str(l)
                .map_err(|e| anyhow::anyhow!("JSONL parse error on line {}: {e}", idx + 1))?;
            list.push(item);
        }
    }
    Ok(list)
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    if !matches!(cli.command, Commands::Mcp) {
        let _ = tracing_subscriber::fmt()
            .with_env_filter(
                EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
            )
            .with_writer(std::io::stderr)
            .try_init();
    }

    let store = Arc::new(RolloutStore::open(&cli.db)?);

    match cli.command {
        Commands::Serve {
            host,
            port,
            seed,
            openai_upstream,
            anthropic_upstream,
            redact,
            redact_pii,
        } => {
            let mut redact_mode = RedactMode::from_str_opt(&redact)
                .ok_or_else(|| anyhow::anyhow!("invalid --redact mode '{redact}' (expected off, audit, redact)"))?;
            if redact_pii {
                redact_mode = RedactMode::Redact;
            }
            if seed && store.storage_stats()?.total_runs == 0 {
                let n = seed_demo_data(&store)?;
                eprintln!(
                    "Seeded {n} realistic multi-turn demo trajectories into {}",
                    cli.db.display()
                );
            }
            let state = AppState::new(store, openai_upstream, anthropic_upstream)
                .with_redact_mode(redact_mode);
            let app = build_router(state);
            let addr = format_bind_addr(&host, port);
            let listener = tokio::net::TcpListener::bind(&addr).await?;
            eprintln!("RolloutDB listening on http://{addr}");
            eprintln!("  API / Studio : http://{addr}/");
            eprintln!("  OpenAI Proxy : http://{addr}/v1/chat/completions");
            eprintln!("  Anthropic    : http://{addr}/v1/messages");
            eprintln!("  MCP Endpoint : http://{addr}/mcp");
            eprintln!("  Redaction    : {}", redact_mode.as_str());
            axum::serve(listener, app)
                .with_graceful_shutdown(shutdown_signal())
                .await?;
        }
        Commands::Seed => {
            let n = seed_demo_data(&store)?;
            println!("Seeded {n} trajectories into {}", cli.db.display());
        }
        Commands::Ingest {
            path,
            redact,
            redact_pii,
        } => {
            let mut redact_mode = RedactMode::from_str_opt(&redact)
                .ok_or_else(|| anyhow::anyhow!("invalid --redact mode '{redact}' (expected off, audit, redact)"))?;
            if redact_pii {
                redact_mode = RedactMode::Redact;
            }
            let content = std::fs::read_to_string(&path)?;
            let reqs = parse_ingest_file(&content)?;
            let res = store.ingest_runs_batch_with_redact(reqs, redact_mode)?;
            println!("Ingested {} runs (redact={}).", res.len(), redact_mode.as_str());
        }
        Commands::Query { query, json } => {
            let res = store.execute_atql(&query, None)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else {
                println!("{}", res.summary);
                println!("{}", res.columns.join(" | "));
                for row in &res.rows {
                    let line = row
                        .iter()
                        .map(|v| match v {
                            serde_json::Value::String(s) => s.clone(),
                            other => other.to_string(),
                        })
                        .collect::<Vec<_>>()
                        .join(" | ");
                    println!("{line}");
                }
            }
        }
        Commands::SeqMatch { pattern, limit } => {
            let hits = store.seq_match(&pattern, limit)?;
            println!("{}", serde_json::to_string_pretty(&hits)?);
        }
        Commands::Cache { run_id } => {
            let report = store.analyze_cache(&run_id)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Commands::Diff { run_a, run_b } => {
            let diff = store.diff_trajectories(&run_a, &run_b)?;
            println!("{}", serde_json::to_string_pretty(&diff)?);
        }
        Commands::Diverge { pass_id, fail_id } => {
            let div = store.diverge(&pass_id, &fail_id)?;
            println!("{}", serde_json::to_string_pretty(&div)?);
        }
        Commands::Fork {
            run_id,
            at_step,
            child_id,
        } => {
            let forked = store.fork_run(&run_id, at_step, child_id)?;
            println!("{}", serde_json::to_string_pretty(&forked)?);
        }
        Commands::Export {
            format,
            out,
            project,
            dataset,
            min_reward,
            nonzero_variance_only,
            require_token_ids,
            min_margin,
            limit,
        } => {
            let opts = RlExportOptions {
                project: project.clone(),
                dataset: dataset.clone(),
                min_reward,
                nonzero_variance_only,
                require_token_ids,
                limit_runs: limit,
            };
            match format.to_ascii_lowercase().as_str() {
                "grpo" | "grpo_jsonl" => {
                    ensure_parent_dir(&out)?;
                    let (summary, jsonl) = store.export_grpo_jsonl(&opts)?;
                    std::fs::write(&out, jsonl)?;
                    println!(
                        "Exported {} GRPO records ({} groups, {} dropped zero-var) -> {}",
                        summary.exported_records,
                        summary.kept_groups,
                        summary.dropped_zero_variance_groups,
                        out.display()
                    );
                }
                "rlpack" => {
                    ensure_parent_dir(&out)?;
                    let (summary, bytes) = store.export_rlpack(&opts)?;
                    std::fs::write(&out, &bytes)?;
                    println!(
                        "Exported {} RLPack records ({} bytes) -> {}",
                        summary.exported_records,
                        bytes.len(),
                        out.display()
                    );
                }
                "dpo" | "dpo_jsonl" => {
                    ensure_parent_dir(&out)?;
                    let pairs =
                        store.mine_dpo_pairs(dataset.as_deref(), min_margin, limit.unwrap_or(500))?;
                    let mut buf = String::new();
                    for p in &pairs {
                        buf.push_str(&serde_json::to_string(p)?);
                        buf.push('\n');
                    }
                    std::fs::write(&out, buf)?;
                    println!("Exported {} DPO pairs -> {}", pairs.len(), out.display());
                }
                "parquet" => {
                    std::fs::create_dir_all(&out)?;
                    let runs_p = out.join("runs.parquet");
                    let steps_p = out.join("steps.parquet");
                    let stats = store.export_parquet(
                        &RunFilter {
                            project,
                            dataset,
                            min_reward,
                            limit,
                            ..Default::default()
                        },
                        &runs_p,
                        &steps_p,
                    )?;
                    println!(
                        "Exported {} runs ({} B) and {} steps ({} B) -> {}",
                        stats.runs_exported,
                        stats.runs_bytes,
                        stats.steps_exported,
                        stats.steps_bytes,
                        out.display()
                    );
                }
                other => anyhow::bail!("unsupported format '{other}'"),
            }
        }
        Commands::Stats => {
            let st = store.storage_stats()?;
            let ca = store.fleet_cache_summary(200)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "storage": st,
                    "cache": ca
                }))?
            );
        }
        Commands::Mcp => {
            run_mcp_stdio(store)?;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_pretty_single_json_array_and_jsonl() {
        let pretty_single = r#"{
            "run_id": "r_pretty",
            "project": "cli",
            "steps": []
        }"#;
        let parsed = parse_ingest_file(pretty_single).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].run_id.as_deref(), Some("r_pretty"));

        let jsonl = "{\"run_id\":\"r1\",\"steps\":[]}\n{\"run_id\":\"r2\",\"steps\":[]}\n";
        assert_eq!(parse_ingest_file(jsonl).unwrap().len(), 2);

        let arr = "[{\"run_id\":\"a1\",\"steps\":[]},{\"run_id\":\"a2\",\"steps\":[]}]";
        assert_eq!(parse_ingest_file(arr).unwrap().len(), 2);

        assert_eq!(format_bind_addr("::1", 8787), "[::1]:8787");
        assert_eq!(format_bind_addr("127.0.0.1", 8787), "127.0.0.1:8787");
    }
}
