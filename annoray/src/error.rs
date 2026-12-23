//! The error types of the data model.

use crate::{DType, Name};

/// The result type of the data model.
pub type Result<T, E = CoreError> = core::result::Result<T, E>;

/// Errors raised while converting indexers into concrete axis selections.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum IndexError {
    /// A scalar index lies outside its dimension.
    #[error("index {index} is out of bounds for dimension {dim:?} of length {len}")]
    OutOfBounds {
        /// The dimension being indexed.
        dim: Name,
        /// The index as given, before negative indices are wrapped.
        index: isize,
        /// The length of the dimension.
        len: usize,
    },
    /// A slice has `step == 0`.
    #[error("slice step cannot be zero")]
    ZeroStep,
    /// An index or slice bound does not fit in `isize`, or arithmetic on it overflowed.
    #[error("index value does not fit in isize")]
    Overflow,
    /// More positional indexers were given than there are dimensions.
    #[error("too many indexers: {given} given for {ndim} dimension(s)")]
    TooManyIndexers {
        /// The number of indexers given, excluding the ellipsis.
        given: usize,
        /// The number of dimensions of the indexed object.
        ndim: usize,
    },
    /// A positional indexer list contains more than one `..`.
    #[error("an ellipsis (`..`) may appear at most once")]
    MultipleEllipsis,
    /// A `..` is used as the indexer of a named dimension.
    #[error("an ellipsis (`..`) is only valid in positional indexing")]
    EllipsisInNamed,
    /// The same dimension is indexed twice in one call.
    #[error("dimension {0:?} is indexed more than once")]
    DuplicateDim(Name),
    /// A string cannot be parsed as an indexer.
    #[error("cannot parse {input:?} as an indexer: {reason}")]
    Parse {
        /// The rejected input.
        input: String,
        /// The reason for the rejection.
        reason: &'static str,
    },
}

/// Errors raised by the core data model.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum CoreError {
    /// The number of dimension names does not match the dimensionality of the array.
    #[error("{ndim}-dimensional data was given {names} dimension name(s)")]
    DimCountMismatch {
        /// The dimensionality of the data.
        ndim: usize,
        /// The number of names given.
        names: usize,
    },
    /// The same dimension name appears twice on one variable.
    #[error("duplicate dimension name {0:?}")]
    DuplicateDim(Name),
    /// No dimension has this name.
    #[error("no dimension named {0:?}")]
    NoSuchDim(Name),
    /// Typed access requested a different element type from the one the data holds.
    #[error("dtype mismatch: expected {expected}, found {found}")]
    DTypeMismatch {
        /// The requested element type.
        expected: DType,
        /// The element type actually stored.
        found: DType,
    },
    /// An indexing error.
    #[error(transparent)]
    Index(#[from] IndexError),
    /// A unit error, such as incompatible units in arithmetic or lookup, or an invalid unit string.
    #[error(transparent)]
    Unit(#[from] annoray_units::UnitError),
    /// No variable or coordinate has this name.
    #[error("no variable or coordinate named {0:?}")]
    NoSuchVariable(Name),
    /// A name is already used by another variable or coordinate.
    #[error("{0:?} already exists")]
    NameConflict(Name),
    /// A dimension would have two different lengths.
    #[error("dimension {dim:?} has length {expected} but a new variable gives it length {found}")]
    DimLengthMismatch {
        /// The name of the dimension.
        dim: Name,
        /// The existing length of the dimension.
        expected: usize,
        /// The conflicting length.
        found: usize,
    },
    /// A coordinate uses a dimension that its data array does not have.
    #[error("coordinate {coord:?} has dimension {dim:?}, which the data does not")]
    CoordDimNotInData {
        /// The name of the coordinate.
        coord: Name,
        /// The extra dimension.
        dim: Name,
    },
    /// Label-based selection requires a dimension coordinate, a 1-D coordinate named after the
    /// dimension.
    #[error("dimension {0:?} has no coordinate to select labels from")]
    NoIndex(Name),
    /// A label was not found along a dimension.
    #[error("label {label} not found along dimension {dim:?}")]
    LabelNotFound {
        /// The name of the dimension.
        dim: Name,
        /// The label, formatted as text.
        label: String,
    },
    /// The operation requires a sorted (monotonic) coordinate.
    #[error("the coordinate of dimension {0:?} is not monotonic")]
    NotMonotonic(Name),
    /// A label cannot be used with this coordinate.
    #[error("invalid label for dimension {dim:?}: {reason}")]
    InvalidLabel {
        /// The name of the dimension.
        dim: Name,
        /// The reason why the label cannot be used.
        reason: String,
    },
    /// Two operands disagree on the coordinate labels of a shared dimension.
    #[error("coordinates along dimension {0:?} differ; align the operands first")]
    NotAligned(Name),
    /// Objects cannot be aligned along a dimension.
    #[error("cannot align along dimension {dim:?}: {reason}")]
    CannotAlign {
        /// The name of the dimension.
        dim: Name,
        /// The reason why the objects cannot be aligned.
        reason: String,
    },
    /// Variables cannot be combined by concatenation or merging.
    #[error("cannot combine {name:?}: {reason}")]
    CannotCombine {
        /// The name of the variable.
        name: Name,
        /// The reason why the variables cannot be combined.
        reason: String,
    },
    /// An operation is not defined for this element type.
    #[error("{op} is not supported for dtype {dtype}")]
    UnsupportedDType {
        /// The operation.
        op: &'static str,
        /// The element type.
        dtype: DType,
    },
    /// Reading lazily loaded data failed.
    #[error("reading data failed: {0}")]
    Read(String),
    /// A file exceeds a read limit ([`ReadLimits`](crate::io::ReadLimits)).
    #[error("{what}: {found} exceeds the read limit of {limit}")]
    Limit {
        /// The quantity that was counted, such as `"values of /group/var"` or
        /// `"bytes of one read"`.
        what: String,
        /// The count that was found.
        found: u64,
        /// The limit.
        limit: u64,
    },
    /// A modification requires the data in memory, so `load()` must be called first.
    #[error("variable data is not loaded; call load() before modifying it")]
    NotLoaded,
    /// A reduction has no valid values, such as the minimum of nothing or the `argmin` of values
    /// that are all NaN.
    #[error("{0} of an empty or all-NaN slice")]
    EmptyReduction(&'static str),
    /// A reduction was requested that it cannot perform.
    #[error("{0}")]
    InvalidReduction(String),
    /// Values cannot be viewed in place as a compile-time quantity type, and must be converted
    /// instead.
    #[error("cannot view in place: {0}")]
    NotViewable(String),
    /// A value has no counterpart in the requested element type, in `astype` or `full_like`.
    #[error("cannot convert {value} to {dtype}: {reason}")]
    Cast {
        /// The value, formatted as text.
        value: String,
        /// The requested element type.
        dtype: DType,
        /// The reason why the value has no counterpart.
        reason: &'static str,
    },
    /// The positions or the value given to `put` do not fit the selection.
    #[error("put: {0}")]
    Put(String),
    /// Integer arithmetic overflowed.
    #[error("integer overflow in {0}")]
    ArithmeticOverflow(&'static str),
}
