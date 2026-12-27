use anyhow::{bail, Result};
use clap::{Parser, Subcommand};
use futures_util::StreamExt;
use rolloutdb_core::{IngestRunRequest, RlExportOptions, RolloutStore, RunFilter};
use rolloutdb_redact::RedactMode;
use rolloutdb_server::{build_router, mcp::run_mcp_stdio, seed::seed_demo_data, AppState};
use std::io::Write;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tracing_subscriber::EnvFilter;

const MAX_REMOTE_INGEST_BYTES: usize = 128 * 1024 * 1024; // 128 MiB cap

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
    /// Ingest trajectories from JSON, JSONL, OTLP, Harbor/Inspect .eval, ATIF, Parquet dir, HTTP(S) URL, or hf://datasets/...
    Ingest {
        /// Local file/dir path, http(s):// URL, or hf://datasets/<owner>/<repo>/<path>
        source: String,
        /// On-ingest secret & PII redaction mode: off | audit | redact
        #[arg(long, env = "ROLLOUTDB_REDACT", default_value = "audit")]
        redact: String,
        /// Shorthand flag to enforce on-ingest secret & PII redaction
        #[arg(long)]
        redact_pii: bool,
        /// Allow fetching remote URLs on loopback / private LAN addresses (cloud metadata IPs remain blocked)
        #[arg(long)]
        allow_private_net: bool,
    },
    /// Search steps using Hybrid BM25+Vector RRF (default) or lexical FTS5 BM25
    Search {
        query: String,
        #[arg(long, default_value_t = 20)]
        limit: u32,
        /// Use lexical BM25 only instead of Hybrid RRF
        #[arg(long)]
        bm25_only: bool,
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

fn ensure_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    Ok(())
}

/// Strictly validate and resolve `hf://datasets/<owner>/<repo>/<file_path>` into a Hugging Face HTTPS URL.
/// Rejects empty segments, `.` / `..` traversal, query strings, fragments, backslashes, and whitespace.
fn resolve_hf_url(src: &str) -> Result<Option<String>> {
    let Some(rest) = src.strip_prefix("hf://datasets/") else {
        return Ok(None);
    };
    if rest.chars().any(|c| c.is_whitespace() || c == '?' || c == '#' || c == '\\') {
        bail!("invalid hf://datasets/ URI: contains disallowed characters");
    }
    let segments: Vec<&str> = rest.split('/').collect();
    if segments.len() < 3 {
        bail!("invalid hf://datasets/ URI: expected hf://datasets/<owner>/<repo>/<path>");
    }
    for seg in &segments {
        if seg.is_empty() || *seg == "." || *seg == ".." {
            bail!("invalid hf://datasets/ URI: empty or traversal path segment");
        }
    }
    let owner = segments[0];
    let repo = segments[1];
    let file_path = segments[2..].join("/");
    Ok(Some(format!(
        "https://huggingface.co/datasets/{owner}/{repo}/resolve/main/{file_path}"
    )))
}

fn is_cloud_metadata_or_link_local(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4.is_link_local() || v4 == Ipv4Addr::new(169, 254, 169, 254),
        IpAddr::V6(v6) => {
            // fe80::/10 link-local or AWS IMDSv2 fd00:ec2::254
            let segs = v6.segments();
            (segs[0] & 0xffc0) == 0xfe80
                || v6 == Ipv6Addr::new(0xfd00, 0x0ec2, 0, 0, 0, 0, 0, 0x0254)
        }
    }
}

fn is_disallowed_ip(ip: IpAddr, allow_private_net: bool) -> bool {
    if is_cloud_metadata_or_link_local(ip) {
        return true;
    }
    if allow_private_net {
        return false;
    }
    match ip {
        IpAddr::V4(v4) => {
            v4.is_loopback()
                || v4.is_private()
                || v4.is_unspecified()
                || v4.is_broadcast()
                || v4.is_multicast()
        }
        IpAddr::V6(v6) => {
            v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_multicast()
                || (v6.segments()[0] & 0xfe00) == 0xfc00 // fc00::/7 ULA
                || v6.to_ipv4_mapped().is_some_and(|m| is_disallowed_ip(IpAddr::V4(m), false))
        }
    }
}

async fn validate_remote_url(raw_url: &str, allow_private_net: bool) -> Result<reqwest::Url> {
    let url = reqwest::Url::parse(raw_url)?;
    let scheme = url.scheme();
    if scheme != "https" && scheme != "http" {
        bail!("unsupported URL scheme '{scheme}' (expected http or https)");
    }
    let Some(host) = url.host_str() else {
        bail!("URL missing host");
    };
    let port = url.port_or_known_default().unwrap_or(443);

    if let Ok(ip) = host.trim_matches(['[', ']']).parse::<IpAddr>() {
        if is_disallowed_ip(ip, allow_private_net) {
            bail!("blocked remote ingest target IP {ip} (pass --allow-private-net for private LAN/loopback)");
        }
        return Ok(url);
    }

    let addrs = tokio::net::lookup_host((host, port)).await?;
    let mut saw_any = false;
    for sa in addrs {
        saw_any = true;
        if is_disallowed_ip(sa.ip(), allow_private_net) {
            bail!(
                "blocked remote ingest host '{host}' resolving to disallowed IP {} (pass --allow-private-net for private LAN/loopback)",
                sa.ip()
            );
        }
    }
    if !saw_any {
        bail!("failed to resolve host '{host}'");
    }
    Ok(url)
}

async fn fetch_remote_bytes(raw_url: &str, allow_private_net: bool) -> Result<Vec<u8>> {
    let url = validate_remote_url(raw_url, allow_private_net).await?;
    let allow_priv = allow_private_net;
    let redirect_policy = reqwest::redirect::Policy::custom(move |attempt| {
        if attempt.previous().len() >= 5 {
            return attempt.error("too many redirects (max 5)");
        }
        if let Some(prev) = attempt.previous().last() {
            if prev.scheme() == "https" && attempt.url().scheme() == "http" {
                return attempt.error("refusing HTTPS to HTTP redirect downgrade");
            }
        }
        if let Some(host) = attempt.url().host_str() {
            if let Ok(ip) = host.trim_matches(['[', ']']).parse::<IpAddr>() {
                if is_disallowed_ip(ip, allow_priv) {
                    return attempt.error("refusing redirect to disallowed IP");
                }
            }
        }
        attempt.follow()
    });

    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(120))
        .redirect(redirect_policy)
        .build()?;

    let resp = client.get(url).send().await?.error_for_status()?;
    if let Some(cl) = resp.content_length() {
        if cl as usize > MAX_REMOTE_INGEST_BYTES {
            bail!(
                "remote payload ({cl} bytes) exceeds {} MiB ingest safety cap",
                MAX_REMOTE_INGEST_BYTES / (1024 * 1024)
            );
        }
    }

    let mut buf = Vec::new();
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let bytes = chunk?;
        if buf.len().saturating_add(bytes.len()) > MAX_REMOTE_INGEST_BYTES {
            bail!(
                "remote payload exceeded {} MiB ingest safety cap",
                MAX_REMOTE_INGEST_BYTES / (1024 * 1024)
            );
        }
        buf.extend_from_slice(&bytes);
    }
    Ok(buf)
}

fn resolve_local_parquet_pair(path: &Path) -> Result<(PathBuf, PathBuf)> {
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if file_name == "steps.parquet" {
        let runs_p = path.with_file_name("runs.parquet");
        if !runs_p.exists() {
            bail!(
                "cannot import '{}' alone: sibling '{}' not found",
                path.display(),
                runs_p.display()
            );
        }
        return Ok((runs_p, path.to_path_buf()));
    }
    let steps_p = path.with_file_name("steps.parquet");
    Ok((path.to_path_buf(), steps_p))
}

fn parse_ingest_file(content: &str) -> Result<Vec<IngestRunRequest>> {
    Ok(rolloutdb_core::importers::parse_auto_format(content)?)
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
            source,
            redact,
            redact_pii,
            allow_private_net,
        } => {
            let mut redact_mode = RedactMode::from_str_opt(&redact)
                .ok_or_else(|| anyhow::anyhow!("invalid --redact mode '{redact}' (expected off, audit, redact)"))?;
            if redact_pii {
                redact_mode = RedactMode::Redact;
            }

            let remote_url = if let Some(hf_url) = resolve_hf_url(&source)? {
                Some(hf_url)
            } else if source.starts_with("http://") || source.starts_with("https://") {
                Some(source.clone())
            } else {
                None
            };

            if let Some(url) = remote_url {
                let bytes = fetch_remote_bytes(&url, allow_private_net).await?;
                let is_parquet = url.to_ascii_lowercase().ends_with(".parquet")
                    || (bytes.len() >= 4 && &bytes[..4] == b"PAR1");
                if is_parquet {
                    let mut tmp = tempfile::NamedTempFile::new()?;
                    tmp.write_all(&bytes)?;
                    tmp.flush()?;
                    let dummy_steps = tmp.path().with_file_name("__no_remote_steps__.parquet");
                    let n = rolloutdb_core::importers::import_parquet_dir(
                        &store,
                        tmp.path(),
                        &dummy_steps,
                        redact_mode,
                    )?;
                    println!(
                        "Imported {n} runs from remote Parquet {} (redact={}).",
                        url,
                        redact_mode.as_str()
                    );
                } else {
                    let text = String::from_utf8(bytes)
                        .map_err(|_| anyhow::anyhow!("remote file is not valid UTF-8 text"))?;
                    let reqs = parse_ingest_file(&text)?;
                    let res = store.ingest_runs_batch_with_redact(reqs, redact_mode)?;
                    println!(
                        "Ingested {} runs from {} (redact={}).",
                        res.len(),
                        url,
                        redact_mode.as_str()
                    );
                }
            } else {
                let path = PathBuf::from(&source);
                if path.is_dir() && path.join("runs.parquet").exists() {
                    let n = rolloutdb_core::importers::import_parquet_dir(
                        &store,
                        path.join("runs.parquet"),
                        path.join("steps.parquet"),
                        redact_mode,
                    )?;
                    println!(
                        "Imported {n} runs from Parquet dir {} (redact={}).",
                        path.display(),
                        redact_mode.as_str()
                    );
                } else if path.extension().and_then(|e| e.to_str()) == Some("parquet") {
                    let (runs_p, steps_p) = resolve_local_parquet_pair(&path)?;
                    let n = rolloutdb_core::importers::import_parquet_dir(
                        &store,
                        &runs_p,
                        &steps_p,
                        redact_mode,
                    )?;
                    println!(
                        "Imported {n} runs from Parquet {} (redact={}).",
                        runs_p.display(),
                        redact_mode.as_str()
                    );
                } else {
                    let content = std::fs::read_to_string(&path)?;
                    let reqs = parse_ingest_file(&content)?;
                    let res = store.ingest_runs_batch_with_redact(reqs, redact_mode)?;
                    println!("Ingested {} runs (redact={}).", res.len(), redact_mode.as_str());
                }
            }
        }
        Commands::Search {
            query,
            limit,
            bm25_only,
        } => {
            if bm25_only {
                let hits = store.search_steps_fts(&query, limit)?;
                println!("{}", serde_json::to_string_pretty(&hits)?);
            } else {
                let hits = store.hybrid_search(&query, limit, None, None)?;
                println!("{}", serde_json::to_string_pretty(&hits)?);
            }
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

    #[test]
    fn validates_hf_urls_ssrf_ips_and_steps_parquet_pairing() {
        assert_eq!(
            resolve_hf_url("hf://datasets/org/repo/data/train.jsonl").unwrap(),
            Some("https://huggingface.co/datasets/org/repo/resolve/main/data/train.jsonl".into())
        );
        assert!(resolve_hf_url("hf://datasets/org/repo/../secret").is_err());
        assert!(resolve_hf_url("hf://datasets/org/repo/file.json?x=1").is_err());
        assert!(resolve_hf_url("hf://datasets//repo/file.json").is_err());
        assert!(resolve_hf_url("hf://datasets/org/repo").is_err());

        // Cloud metadata IP always blocked even with allow_private_net=true
        assert!(is_disallowed_ip("169.254.169.254".parse().unwrap(), true));
        assert!(is_disallowed_ip("127.0.0.1".parse().unwrap(), false));
        assert!(!is_disallowed_ip("127.0.0.1".parse().unwrap(), true));

        // steps.parquet without sibling runs.parquet returns clear error instead of self-aliasing
        let dir = tempfile::tempdir().unwrap();
        let steps_only = dir.path().join("steps.parquet");
        std::fs::write(&steps_only, b"PAR1").unwrap();
        assert!(resolve_local_parquet_pair(&steps_only).is_err());

        let runs_p = dir.path().join("runs.parquet");
        std::fs::write(&runs_p, b"PAR1").unwrap();
        let (r, s) = resolve_local_parquet_pair(&steps_only).unwrap();
        assert_eq!(r, runs_p);
        assert_eq!(s, steps_only);
    }
}
