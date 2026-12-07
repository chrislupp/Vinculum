//! Structured errors shared by every Vinculum crate.

/// Broad classification of a failure, suitable for programmatic matching.
///
/// The accompanying [`Error::message`] carries the human-readable detail.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ErrorKind {
    /// The model structure is invalid (duplicate names, size mismatches,
    /// conflicting connections, or missing registrations).
    InvalidModel,
    /// A discipline or variable name was not found.
    UnknownName,
    /// An operation requires [`crate::Model::setup`] to have been called.
    NotReady,
    /// The model structure is frozen after setup.
    Frozen,
    /// Caller-supplied numerical data or dimensions are invalid.
    InvalidInput,
    /// A coupled Jacobian is singular or numerically singular.
    Singular,
    /// A solve produced non-finite values.
    NonFinite,
    /// A user-supplied solver callback failed or returned invalid data.
    Callback,
    /// A linear-algebra backend reported an error.
    Backend,
}

/// Error returned by every fallible Vinculum operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    kind: ErrorKind,
    message: String,
}

impl Error {
    /// Creates an error with a classification and message.
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }
    /// Classification of the failure.
    pub fn kind(&self) -> ErrorKind {
        self.kind
    }
    /// Human-readable description of the failure.
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

/// Returns `Err` with the given kind and message unless `condition` holds.
pub fn require(condition: bool, kind: ErrorKind, message: &str) -> Result<(), Error> {
    if condition {
        Ok(())
    } else {
        Err(Error::new(kind, message))
    }
}
