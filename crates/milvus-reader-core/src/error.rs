use thiserror::Error;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Error)]
pub enum Error {
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    #[error("unsupported legacy format (zero-legacy policy): {0}")]
    UnsupportedLegacy(String),

    #[error("manifest error: {0}")]
    Manifest(String),

    #[error("storage I/O error: {0}")]
    Storage(#[from] object_store::Error),

    #[error("avro decode error: {0}")]
    Avro(#[from] apache_avro::Error),

    #[error("json decode error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("arrow error: {0}")]
    Arrow(#[from] arrow_schema::ArrowError),

    #[error("parquet error: {0}")]
    Parquet(#[from] parquet::errors::ParquetError),

    #[error("vortex error: {0}")]
    Vortex(#[from] vortex::error::VortexError),

    #[error("data integrity error: {0}")]
    Integrity(String),

    #[error("url parse error: {0}")]
    Url(#[from] url::ParseError),

    #[error("control plane error: {0}")]
    ControlPlane(String),

    #[error("http error: {0}")]
    Http(#[from] reqwest::Error),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[cfg(feature = "knowhere")]
    #[error("knowhere error: {0}")]
    Knowhere(#[from] milvus_knowhere::KnowhereError),

    #[cfg(feature = "tantivy")]
    #[error("tantivy index error: {0}")]
    Tantivy(#[from] milvus_tantivy::TantivyIndexError),
}
