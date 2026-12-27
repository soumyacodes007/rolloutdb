pub mod atql;
pub mod error;
pub mod export;
pub mod forensics;
pub mod importers;
pub mod merkle;
pub mod models;
pub mod redact_integration;
pub mod schema;
pub mod search;
pub mod seq_match;
pub mod store;
pub mod token_codec;

pub use atql::QueryResult;
pub use error::{Result, RolloutError};
pub use export::{DpoPair, GrpoExportSummary, GrpoRecord, ParquetExportStats, RlExportOptions};
pub use forensics::{
    BustedRunSummary, CacheAnalysisReport, CacheBustCause, DiffOp, DiffRow, DiffStepSide,
    DivergenceReport, ErrorCluster, FleetCacheSummary, ForkResult, ToolCassette, TrajectoryDiff,
    TurnCacheEvent,
};
pub use models::*;
pub use search::HybridSearchHit;
pub use seq_match::SeqMatchResult;
pub use store::RolloutStore;
