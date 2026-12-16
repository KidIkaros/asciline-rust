//! The chunk grid: after a key, a stream is a sequence of chunks of
//! [`CHUNK_FRAMES`] coded frames, the key's chunk first.
//!
//! In the owner's scheme every chunk starts with its high-quality frame (the
//! flat cadence's base frame, L1T2's strong T0, L1T3's T0), the frame the
//! rest of the chunk and the next chunk's first frame predict from; the grid
//! only places frames, and the structure and the cadence decide what each
//! actually references and how finely it is coded. A chunk is even or odd
//! by its index from where its caller counts, normally the key
//! ([`Parity`]): where the high-quality treatment comes
//! every eight frames (the flat cadence's period-8 start-up, or a period-8
//! cadence throughout), an even chunk's first frame takes the full treatment
//! and an odd chunk's the weaker one ([`HqChunks`]), so one four-frame grid
//! carries both periods and no second grid exists (owner, 2026-12-05).

/// Coded frames of one chunk.
pub const CHUNK_FRAMES: u64 = 4;

/// Chunks in one cycle of an every-other-chunk cadence.
const CHUNKS_PER_PAIR: u64 = 2;

/// Whether a chunk is even or odd, counted from the key's chunk (even).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Parity {
    /// Chunks 0, 2, 4, ... from the key.
    Even,
    /// Chunks 1, 3, 5, ... from the key.
    Odd,
}

/// Where a frame sits on the chunk grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkPosition {
    /// Index of the chunk from the key's chunk (0).
    pub chunk: u64,
    /// Position in the chunk, `0..CHUNK_FRAMES`; 0 is its high-quality frame.
    pub frame: u8,
}

impl ChunkPosition {
    /// The position of the frame `distance` frames after the last key.
    #[must_use]
    pub const fn at(distance: u64) -> Self {
        Self {
            chunk: distance / CHUNK_FRAMES,
            // Below CHUNK_FRAMES, so it fits.
            frame: (distance % CHUNK_FRAMES) as u8,
        }
    }

    /// Whether the frame is its chunk's first, high-quality frame.
    #[must_use]
    pub const fn is_start(self) -> bool {
        self.frame == 0
    }

    /// The parity of the frame's chunk.
    #[must_use]
    pub const fn parity(self) -> Parity {
        if self.chunk.is_multiple_of(CHUNKS_PER_PAIR) {
            Parity::Even
        } else {
            Parity::Odd
        }
    }
}

/// Which chunks' first frame takes the full high-quality treatment: a
/// pseudo-layer cadence period on the chunk grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HqChunks {
    /// Every chunk (period 4).
    Every,
    /// Even chunks only (period 8); an odd chunk's first frame takes the
    /// weaker treatment.
    Even,
}

impl HqChunks {
    /// The chunks a cadence of `period` frames boosts; `None` for period 1
    /// (or 0: no cadence). Any other period is off the grid
    /// ([`cadence_period_on_grid`]).
    #[must_use]
    pub const fn of_period(period: u64) -> Option<Self> {
        match period {
            CHUNK_FRAMES => Some(Self::Every),
            p if p == CHUNK_FRAMES * CHUNKS_PER_PAIR => Some(Self::Even),
            _ => None,
        }
    }

    /// The cadence period in frames.
    #[must_use]
    pub const fn period(self) -> u64 {
        match self {
            Self::Every => CHUNK_FRAMES,
            Self::Even => CHUNK_FRAMES * CHUNKS_PER_PAIR,
        }
    }

    /// Whether a chunk of `parity` takes the full treatment.
    #[must_use]
    pub const fn full(self, parity: Parity) -> bool {
        matches!(
            (self, parity),
            (Self::Every, _) | (Self::Even, Parity::Even)
        )
    }
}

/// Whether a cadence period (as configured, rounded) lies on the chunk
/// grid: 0 or 1 (no cadence), one chunk or two.
#[must_use]
pub const fn cadence_period_on_grid(period: u64) -> bool {
    period <= 1 || HqChunks::of_period(period).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_count_four_frames_from_the_key() {
        let at = |d| ChunkPosition::at(d);
        assert!(at(0).is_start() && at(0).parity() == Parity::Even);
        assert_eq!(at(3), ChunkPosition { chunk: 0, frame: 3 });
        assert!(at(4).is_start() && at(4).parity() == Parity::Odd);
        assert!(at(8).is_start() && at(8).parity() == Parity::Even);
    }

    #[test]
    fn periods_four_and_eight_are_every_and_even_chunks() {
        assert_eq!(HqChunks::of_period(4), Some(HqChunks::Every));
        assert_eq!(HqChunks::of_period(8), Some(HqChunks::Even));
        assert!(HqChunks::Every.full(Parity::Odd));
        assert!(HqChunks::Even.full(Parity::Even) && !HqChunks::Even.full(Parity::Odd));
        for period in [0, 1, 4, 8] {
            assert!(cadence_period_on_grid(period));
        }
        for period in [2, 3, 5, 6, 7, 12, 16] {
            assert!(!cadence_period_on_grid(period));
        }
    }
}
