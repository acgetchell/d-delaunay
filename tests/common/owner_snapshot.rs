//! Complete public state of a triangulation before a fallible operation.

#![forbid(unsafe_code)]

use delaunay::prelude::construction::{GlobalTopology, TopologyGuarantee};
use delaunay::prelude::pachner::{SimplexKey, TopologyOwner, VertexKey};
use delaunay::prelude::triangulation::{NeighborSlot, Triangulation};
use delaunay::prelude::validation::ValidationPolicy;
use delaunay::tds::TopologyOwnerId;
use uuid::Uuid;

/// Failed attempts must preserve live identities, geometry, and owner metadata,
/// unlike successful roundtrips that may legitimately replace simplex keys.
#[derive(Debug, PartialEq, Eq)]
pub struct FailureSnapshot<const D: usize> {
    owner: TopologyOwnerId,
    generation: u64,
    global_topology: GlobalTopology<D>,
    topology_guarantee: TopologyGuarantee,
    validation_policy: ValidationPolicy,
    vertices: Vec<VertexFailureSnapshot<D>>,
    simplices: Vec<SimplexFailureSnapshot<D>>,
}

#[derive(Debug, PartialEq, Eq)]
struct VertexFailureSnapshot<const D: usize> {
    key: VertexKey,
    uuid: Uuid,
    coordinates: [u64; D],
    data: Option<()>,
    hint: Option<SimplexKey>,
    incident: Vec<SimplexKey>,
}

#[derive(Debug, PartialEq, Eq)]
struct SimplexFailureSnapshot<const D: usize> {
    key: SimplexKey,
    uuid: Uuid,
    vertices: Vec<VertexKey>,
    neighbors: Option<Vec<NeighborSlot>>,
    periodic_offsets: Option<Vec<[i8; D]>>,
    data: Option<()>,
}

/// Record each identity, vertex hint and simplex slot without serialization.
pub fn snapshot_failure_state<K, const D: usize>(
    tri: &Triangulation<K, (), (), D>,
) -> FailureSnapshot<D> {
    FailureSnapshot {
        owner: tri.topology_owner_id(),
        generation: tri.topology_generation(),
        global_topology: tri.global_topology(),
        topology_guarantee: tri.topology_guarantee(),
        validation_policy: tri.validation_policy(),
        vertices: tri
            .vertices()
            .map(|(key, vertex)| VertexFailureSnapshot {
                key,
                uuid: vertex.uuid(),
                coordinates: vertex.point().coords().map(f64::to_bits),
                data: vertex.data().copied(),
                hint: vertex.incident_simplex(),
                incident: tri.adjacent_simplices(key).collect(),
            })
            .collect(),
        simplices: tri
            .simplices()
            .map(|(key, simplex)| SimplexFailureSnapshot {
                key,
                uuid: simplex.uuid(),
                vertices: simplex.vertices().to_vec(),
                // Preserve unassigned slots rather than requiring the stricter
                // checkpoint serialization contract for a single simplex.
                neighbors: simplex.neighbor_slots().map(|slots| slots.to_vec()),
                periodic_offsets: simplex.periodic_vertex_offsets().map(<[_]>::to_vec),
                data: simplex.data().copied(),
            })
            .collect(),
    }
}
