//! The version of the format a model is saved in, written into every saved model.

/// Saved as the number of the format, and loaded only if it is one this version of the crate reads.
///
/// A format is never changed once released: a change that old saves can't load gets a new number,
/// and the crate keeps reading the old ones. `tests/saves` keeps a model saved in each.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Format;

/// The format models are saved in.
#[cfg(feature = "serde")]
const FORMAT: u32 = 1;

#[cfg(feature = "serde")]
impl serde::Serialize for Format {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_u32(FORMAT)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for Format {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let format = u32::deserialize(deserializer)?;
        if format == FORMAT {
            Ok(Self)
        } else {
            Err(serde::de::Error::custom(format_args!(
                "the model was saved in format {format}, and this version of recommend reads \
                 format {FORMAT}"
            )))
        }
    }
}
