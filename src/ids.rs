use std::borrow::Borrow;
use std::collections::{HashMap, HashSet};
use std::hash::Hash;

/// Numbers the caller's ids 0, 1, 2, ... in the order they first appear.
#[derive(Debug, Clone)]
pub(crate) struct Ids<T> {
    ids: Vec<T>,
    numbers: HashMap<T, usize>,
}

impl<T: Clone + Eq + Hash> Ids<T> {
    pub(crate) fn new() -> Self {
        Self {
            ids: Vec::new(),
            numbers: HashMap::new(),
        }
    }

    /// The id's number, giving it the next one if it is new.
    pub(crate) fn number(&mut self, id: T) -> usize {
        if let Some(&number) = self.numbers.get(&id) {
            return number;
        }
        let number = self.ids.len();
        self.ids.push(id.clone());
        self.numbers.insert(id, number);
        number
    }

    /// The id's number, if it has one.
    pub(crate) fn find<Q>(&self, id: &Q) -> Option<usize>
    where
        T: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        self.numbers.get(id).copied()
    }

    /// The numbers of the ids that have one, in order, with repeats left out.
    pub(crate) fn find_all(&self, ids: &[T]) -> Vec<usize> {
        let mut seen = HashSet::new();
        let numbers = ids.iter().filter_map(|id| self.find(id));
        numbers.filter(|&number| seen.insert(number)).collect()
    }
}

impl<T> Ids<T> {
    /// Every id, in number order.
    pub(crate) fn as_slice(&self) -> &[T] {
        &self.ids
    }
}

/// Saved as the list of ids. The numbers follow from it.
#[cfg(feature = "serde")]
impl<T: serde::Serialize> serde::Serialize for Ids<T> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.ids.serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de, T> serde::Deserialize<'de> for Ids<T>
where
    T: serde::Deserialize<'de> + Clone + Eq + Hash,
{
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let ids = Vec::<T>::deserialize(deserializer)?;
        let numbers: HashMap<T, usize> = ids.iter().cloned().zip(0..).collect();
        if numbers.len() != ids.len() {
            return Err(serde::de::Error::custom("an id appears twice"));
        }
        Ok(Self { ids, numbers })
    }
}
