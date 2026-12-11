//! Frontier viewpoint discovery for `ExploreDetour` and `ExploreArea`.

use std::collections::{HashSet, VecDeque};

use crate::nav::BlockPos;
use crate::vision::FogOfWar;

const CARDINALS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

/// Finds reachable known standable positions within `max_radius` of `origin` that border
/// at least one `NavCell::Unknown` voxel, ordered by closeness to `goal` (then `origin`).
///
/// Deduplicates candidates within 2 blocks of an already-selected frontier so detour
/// exploration spreads out across distinct viewpoints.
pub fn find_frontiers(
    fog: &FogOfWar,
    origin: BlockPos,
    goal: BlockPos,
    max_radius: u16,
    max_results: usize,
) -> Vec<BlockPos> {
    if max_results == 0 || max_radius == 0 {
        return Vec::new();
    }

    let r = max_radius as i32;
    let mut visited = HashSet::new();
    let mut queue = VecDeque::new();
    let mut candidates = Vec::new();

    visited.insert(origin);
    queue.push_back(origin);

    while let Some(pos) = queue.pop_front() {
        if is_frontier_cell(fog, pos) && pos != origin {
            candidates.push(pos);
        }

        for (dx, dz) in CARDINALS {
            let nx = pos.x + dx;
            let nz = pos.z + dz;
            if (nx - origin.x).abs() > r || (nz - origin.z).abs() > r {
                continue;
            }

            // Try flat (dy=0), step-up (dy=+1), and step-down (dy=-1)
            for dy in [0, 1, -1] {
                let ny = pos.y + dy;
                if (ny - origin.y).abs() > r {
                    continue;
                }
                let next = BlockPos::new(nx, ny, nz);
                if visited.contains(&next) {
                    continue;
                }
                if dy == 1 && !fog.get(pos.x, pos.y + 2, pos.z).is_passable() {
                    continue;
                }
                if fog.is_standable(next.x, next.y, next.z) {
                    visited.insert(next);
                    queue.push_back(next);
                    break;
                }
            }
        }
    }

    candidates.sort_by_key(|&p| (p.manhattan_dist(goal), p.manhattan_dist(origin)));

    let mut selected: Vec<BlockPos> = Vec::with_capacity(max_results.min(candidates.len()));
    for cand in candidates {
        if selected.len() >= max_results {
            break;
        }
        let too_close = selected.iter().any(|&s| s.dist_sq(cand) < 4);
        if !too_close {
            selected.push(cand);
        }
    }
    selected
}

#[inline]
fn is_frontier_cell(fog: &FogOfWar, pos: BlockPos) -> bool {
    for (dx, dz) in CARDINALS {
        let nx = pos.x + dx;
        let nz = pos.z + dz;
        if fog.get(nx, pos.y, nz).is_unknown()
            || fog.get(nx, pos.y + 1, nz).is_unknown()
            || fog.get(nx, pos.y - 1, nz).is_unknown()
        {
            return true;
        }
    }
    false
}
