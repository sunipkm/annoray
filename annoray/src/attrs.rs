//! Attributes of variables and datasets.

use indexmap::IndexMap;

use crate::Name;

/// An ordered map of attributes, as in netCDF.
pub type Attrs = IndexMap<Name, AttrValue>;

/// An attribute value.
/// Numeric attributes are always 1-D, as in netCDF.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
#[allow(missing_docs)]
pub enum AttrValue {
    Str(String),
    /// A list of strings, as in netCDF-4 `NC_STRING` attributes.
    Strs(Vec<String>),
    I8(Vec<i8>),
    I16(Vec<i16>),
    I32(Vec<i32>),
    I64(Vec<i64>),
    U8(Vec<u8>),
    U16(Vec<u16>),
    U32(Vec<u32>),
    U64(Vec<u64>),
    F32(Vec<f32>),
    F64(Vec<f64>),
}

impl AttrValue {
    /// Return the attribute as one string, for a `Str` or for a `Strs` of one element.
    /// Both netCDF4-python and xarray write non-ASCII text as an `NC_STRING` array of one element,
    /// and read both forms as one `str`.
    /// Returns `None` for any other value.
    #[must_use]
    pub fn as_text(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            Self::Strs(v) => match v.as_slice() {
                [s] => Some(s),
                _ => None,
            },
            _ => None,
        }
    }
}

impl From<&str> for AttrValue {
    fn from(s: &str) -> Self {
        Self::Str(s.to_owned())
    }
}

impl From<String> for AttrValue {
    fn from(s: String) -> Self {
        Self::Str(s)
    }
}

macro_rules! numeric_attr {
    ($($var:ident $ty:ty),* $(,)?) => {$(
        impl From<$ty> for AttrValue {
            fn from(v: $ty) -> Self {
                Self::$var(vec![v])
            }
        }
        impl From<Vec<$ty>> for AttrValue {
            fn from(v: Vec<$ty>) -> Self {
                Self::$var(v)
            }
        }
        impl From<&[$ty]> for AttrValue {
            fn from(v: &[$ty]) -> Self {
                Self::$var(v.to_vec())
            }
        }
    )*};
}

numeric_attr!(
    I8 i8, I16 i16, I32 i32, I64 i64, U8 u8, U16 u16, U32 u32, U64 u64, F32 f32, F64 f64,
);

/// Return the attributes of the result of an operation from those of its operands, as xarray's
/// default `combine_attrs="drop_conflicts"` does.
/// The result is the union of the attributes, without the keys to which the operands give different
/// values.
pub(crate) fn drop_conflicts(a: &Attrs, b: &Attrs) -> Attrs {
    let mut out: Attrs = a
        .iter()
        .filter(|(k, v)| b.get(*k).is_none_or(|w| w == *v))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    for (k, v) in b {
        if !a.contains_key(k) {
            out.insert(k.clone(), v.clone());
        }
    }
    out
}
