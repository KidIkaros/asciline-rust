//! What the receiver reported, as the application passes it on
//! ([`super::RateControl::receiver_report`]): acknowledged and lost
//! pictures, a key request, and the transport's packet loss rate. Between
//! inputs, in the order the application made the calls; per RTCP packet,
//! so rare.
//!
//! Event identity: a picture is named by its [`super::PictureIds::picture`]
//! id, the id the controller was given at its `compute`. The application
//! names a picture by the `FrameMetadata::index` it was handed; on a
//! single-layer stream that index is the picture's id, so the encoder
//! passes it unchanged. A spatial stream's public address (a temporal-unit
//! index and a spatial id) names several coded pictures: the encoder
//! delivers each named picture's own id (a whole unit acknowledged or lost:
//! one report per picture, bottom up), for the latest 256 units it coded
//! (`encoder/plugged_spatial.rs`); a report on a unit not coded or older is
//! not delivered.
//!
//! What the encoder does about a report (long-term reference recovery, a
//! key, a layer repair) is structure, and stays the encoder's; the
//! controller hears it to price what it codes next (a large key's risk of
//! not arriving whole, a key that has to be sent again).

/// One receiver report ([`super::RateControl::receiver_report`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ReceiverReport {
    /// The receiver decoded the picture. Receivers repeat reports, and a
    /// late one can follow a loss report of the same picture: the
    /// controller keeps the first it hears of each picture, if it cares.
    Acknowledged {
        /// The picture's id (module doc, "Event identity").
        picture: u64,
    },
    /// The receiver is missing the picture: every report is forwarded,
    /// repeats included (see [`Self::Acknowledged`]).
    Lost {
        /// The picture's id (module doc, "Event identity").
        picture: u64,
    },
    /// The next input will be coded as a key ([`super::KeyCause::Requested`])
    /// because of a receiver report: heard when it is decided, before that
    /// input's `advance`.
    KeyRequested(KeyRequest),
    /// The transport's packet loss rate, 0..1, as the application passed it
    /// (the encoder does not clamp it). Sent again to a controller installed
    /// after it was given, before its first input.
    PacketLossRate(f64),
}

/// Why a key is requested ([`ReceiverReport::KeyRequested`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyRequest {
    /// The application asked for one (a receiver's picture loss
    /// indication, PLI): it can follow the loss of a key, so a controller
    /// may shrink the next.
    Receiver,
    /// The encoder answers the [`ReceiverReport::Lost`] heard just before
    /// with a key: a referenced picture since the last key or recovery
    /// picture is lost and no long-term reference can recover it. Not a
    /// second request from the receiver: a repeated loss report while the
    /// key is still to be coded brings another (the encoder codes one key).
    LossRepair,
}
