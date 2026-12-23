//! Groups: the hierarchy, attributes and consolidated metadata.

use serde_json::{Map, Value, json};

use crate::array::{Array, json_of, pretty};
use crate::store::{Store, join};
use crate::{Error, ZarrFormat};

/// A group in a store.
#[derive(Debug, Clone)]
pub struct Group {
    store: Store,
    path: String,
    format: ZarrFormat,
    attrs: Map<String, Value>,
}

/// A member of a group.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum Node {
    /// A subgroup.
    Group(Group),
    /// An array.
    Array(Array),
}

/// The format of a node, whether the node is a group, and its attributes.
type Kind = (ZarrFormat, bool, Map<String, Value>);

fn kind(store: &Store, path: &str) -> Result<Option<Kind>, Error> {
    if let Some(b) = store.get(&join(path, "zarr.json"))? {
        let meta = json_of(&b, "zarr.json")?;
        let attrs = match meta.get("attributes") {
            Some(Value::Object(m)) => m.clone(),
            _ => Map::new(),
        };
        return Ok(match meta.get("node_type").and_then(Value::as_str) {
            Some("group") => Some((ZarrFormat::V3, true, attrs)),
            Some("array") => Some((ZarrFormat::V3, false, attrs)),
            _ => None,
        });
    }
    let attrs = || -> Result<Map<String, Value>, Error> {
        Ok(match store.get(&join(path, ".zattrs"))? {
            Some(a) => match json_of(&a, ".zattrs")? {
                Value::Object(m) => m,
                _ => Map::new(),
            },
            None => Map::new(),
        })
    };
    if store.get(&join(path, ".zgroup"))?.is_some() {
        return Ok(Some((ZarrFormat::V2, true, attrs()?)));
    }
    if store.get(&join(path, ".zarray"))?.is_some() {
        return Ok(Some((ZarrFormat::V2, false, attrs()?)));
    }
    Ok(None)
}

impl Group {
    /// Open the group at `path` (`""` for the root), in v2 or v3.
    ///
    /// # Errors
    /// [`Error::NotFound`] if there is no group, and [`Error::Invalid`] for malformed metadata.
    pub fn open(store: &Store, path: &str) -> Result<Self, Error> {
        match kind(store, path)? {
            Some((format, true, attrs)) => Ok(Self {
                store: store.clone(),
                path: path.to_owned(),
                format,
                attrs,
            }),
            _ => Err(Error::NotFound(format!(
                "group {path:?} in {}",
                store.root().display()
            ))),
        }
    }

    /// Create the group at `path` with `attrs`, replacing its metadata and keeping its members.
    ///
    /// # Errors
    /// [`Error::Io`] if the metadata cannot be written.
    pub fn create(
        store: &Store,
        path: &str,
        format: ZarrFormat,
        attrs: Map<String, Value>,
    ) -> Result<Self, Error> {
        let g = Self {
            store: store.clone(),
            path: path.to_owned(),
            format,
            attrs,
        };
        g.write_meta()?;
        Ok(g)
    }

    fn write_meta(&self) -> Result<(), Error> {
        match self.format {
            ZarrFormat::V2 => {
                self.store.set(
                    &join(&self.path, ".zgroup"),
                    &pretty(&json!({"zarr_format": 2}))?,
                )?;
                self.store.set(
                    &join(&self.path, ".zattrs"),
                    &pretty(&Value::Object(self.attrs.clone()))?,
                )
            }
            ZarrFormat::V3 => self.store.set(
                &join(&self.path, "zarr.json"),
                &pretty(
                    &json!({"zarr_format": 3, "node_type": "group", "attributes": self.attrs}),
                )?,
            ),
        }
    }

    /// The path of the group (`""` at the root).
    #[must_use]
    pub fn path(&self) -> &str {
        &self.path
    }

    /// The format of the group.
    #[must_use]
    pub fn format(&self) -> ZarrFormat {
        self.format
    }

    /// The store that holds the group.
    #[must_use]
    pub fn store(&self) -> &Store {
        &self.store
    }

    /// The user attributes of the group.
    #[must_use]
    pub fn attrs(&self) -> &Map<String, Value> {
        &self.attrs
    }

    /// Replace the user attributes.
    ///
    /// # Errors
    /// [`Error::Io`] if the metadata cannot be written.
    pub fn set_attrs(&mut self, attrs: Map<String, Value>) -> Result<(), Error> {
        self.attrs = attrs;
        self.write_meta()
    }

    /// The members of the group, by name.
    /// Directories that are neither groups nor arrays are skipped.
    ///
    /// # Errors
    /// [`Error::Io`] if the store cannot be read, and [`Error::Invalid`] or [`Error::Unsupported`]
    /// for an unreadable array.
    pub fn members(&self) -> Result<Vec<(String, Node)>, Error> {
        let mut out = Vec::new();
        for name in self.store.children(&self.path)? {
            let p = join(&self.path, &name);
            match kind(&self.store, &p)? {
                Some((_, true, _)) => out.push((name, Node::Group(Self::open(&self.store, &p)?))),
                Some((_, false, _)) => out.push((name, Node::Array(Array::open(&self.store, &p)?))),
                None => {}
            }
        }
        Ok(out)
    }

    /// The array `name` in this group.
    ///
    /// # Errors
    /// As for [`Array::open`].
    pub fn array(&self, name: &str) -> Result<Array, Error> {
        Array::open(&self.store, &join(&self.path, name))
    }

    /// The subgroup `name` of this group.
    ///
    /// # Errors
    /// As for [`Group::open`].
    pub fn group(&self, name: &str) -> Result<Self, Error> {
        Self::open(&self.store, &join(&self.path, name))
    }

    /// Write consolidated metadata for everything below this group, so that readers that expect it
    /// (xarray and zarr-python) open the store with one read.
    /// The metadata is `.zmetadata` in v2, and `consolidated_metadata` in the `zarr.json` of this
    /// group in v3 (an extension of zarr-python).
    ///
    /// # Errors
    /// [`Error::Io`] if the store cannot be read or written, and [`Error::Invalid`] for malformed
    /// metadata below the group.
    pub fn consolidate(&self) -> Result<(), Error> {
        let mut entries = Map::new();
        self.collect(&self.path, &mut entries)?;
        match self.format {
            ZarrFormat::V2 => {
                let mut meta = Map::new();
                if let Some(b) = self.store.get(&join(&self.path, ".zgroup"))? {
                    meta.insert(".zgroup".into(), json_of(&b, ".zgroup")?);
                }
                meta.insert(".zattrs".into(), Value::Object(self.attrs.clone()));
                meta.extend(entries);
                let doc = json!({"zarr_consolidated_format": 1, "metadata": meta});
                self.store
                    .set(&join(&self.path, ".zmetadata"), &pretty(&doc)?)
            }
            ZarrFormat::V3 => {
                let doc = json!({
                    "zarr_format": 3,
                    "node_type": "group",
                    "attributes": self.attrs,
                    "consolidated_metadata": {"kind": "inline", "must_understand": false, "metadata": entries},
                });
                self.store
                    .set(&join(&self.path, "zarr.json"), &pretty(&doc)?)
            }
        }
    }

    fn collect(&self, base: &str, out: &mut Map<String, Value>) -> Result<(), Error> {
        let rel = |p: &str| -> String {
            p.strip_prefix(base)
                .unwrap_or(p)
                .trim_start_matches('/')
                .to_owned()
        };
        for name in self.store.children(base)? {
            let p = join(base, &name);
            match self.format {
                ZarrFormat::V2 => {
                    for file in [".zgroup", ".zarray", ".zattrs"] {
                        if let Some(b) = self.store.get(&join(&p, file))? {
                            out.insert(format!("{}/{file}", rel(&p)), json_of(&b, file)?);
                        }
                    }
                }
                ZarrFormat::V3 => {
                    if let Some(b) = self.store.get(&join(&p, "zarr.json"))? {
                        let mut v = json_of(&b, "zarr.json")?;
                        if let Value::Object(m) = &mut v {
                            m.remove("consolidated_metadata");
                        }
                        out.insert(rel(&p), v);
                    }
                }
            }
            if matches!(kind(&self.store, &p)?, Some((_, true, _))) {
                let base_rel = p.clone();
                let mut sub = Map::new();
                self.collect(&base_rel, &mut sub)?;
                for (k, v) in sub {
                    out.insert(format!("{}/{k}", rel(&p)), v);
                }
            }
        }
        Ok(())
    }
}
