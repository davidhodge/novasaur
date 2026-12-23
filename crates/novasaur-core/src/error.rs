use thiserror::Error;

/// Errors returned by the `novasaur-core` engine.
#[derive(Debug, Error)]
pub enum NovasaurError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Parquet error: {0}")]
    Parquet(#[from] parquet::errors::ParquetError),

    #[error("Arrow error: {0}")]
    Arrow(#[from] arrow_schema::ArrowError),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("Invalid packet: {0}")]
    InvalidPacket(String),

    #[error("Checksum mismatch: {0}")]
    ChecksumMismatch(String),

    #[error("Compression error: {0}")]
    Compression(String),

    #[error("Thrift parse error: {0}")]
    Thrift(String),

    #[error("Unsupported format or encoding: {0}")]
    Unsupported(String),
}

pub type Result<T> = std::result::Result<T, NovasaurError>;
