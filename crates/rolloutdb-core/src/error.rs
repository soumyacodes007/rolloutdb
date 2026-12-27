use thiserror::Error;

#[derive(Debug, Error)]
pub enum RolloutError {
    #[error("database error: {0}")]
    Db(#[from] rusqlite::Error),

    #[error("serialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("not found: {0}")]
    NotFound(String),

    #[error("invalid input: {0}")]
    InvalidInput(String),

    #[error("query rejected: {0}")]
    QueryRejected(String),

    #[error("query parse error: {0}")]
    QueryParse(String),

    #[error("unsafe query: {0}")]
    UnsafeQuery(String),

    #[error("codec error: {0}")]
    Codec(String),
}

pub type Result<T> = std::result::Result<T, RolloutError>;
